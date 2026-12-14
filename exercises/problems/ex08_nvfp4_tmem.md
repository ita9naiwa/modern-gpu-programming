# ex08: MXFP4, MXFP8, and NVFP4 quantization, TMEM size, and WGMMA versus tcgen05

> Worked solution to read first: [Chapter 9, Practice 1](../../chapters/ch09.html#ch08:p01). Then solve the problems below.

Related chapter: Chapter 9 (`ch08` semantic ID: Blackwell tcgen05, TMEM, 2-CTA clusters, and block-scaled low precision). Solution module: `exercises/solutions/ex08_nvfp4_tmem.py`.
This is a CPU exercise. It covers only the numeric rules: formats, rounding, and size calculations.

---

## Problem 1 (easy): The E2M1 value grid and rounding

E2M1 is a 4-bit floating-point format. It has 1 sign bit, 2 exponent bits, and 1 mantissa bit. The exponent bias is 1.

(a) List the 8 non-negative values that E2M1 can represent. (b) Quantize the values 2.4, 2.5, 5.0, 7.3, −0.2, and 0.75 with round-to-nearest-even. This rule rounds to the nearest representable value, and on an exact midpoint tie it picks the neighbor whose code is even.

- Hint: For a positive 3-bit code `(e, m)`, where the exponent `e` is in {0, 1, 2, 3} and the mantissa bit `m` is in {0, 1}, the rule is as follows. If `e = 0`, the value is a subnormal number (a very small number near 0) equal to `m × 0.5`. If `e ≥ 1`, the value is `(1 + m/2) × 2^(e−1)`. A tie happens at the midpoint between two neighboring values. A value above 6 saturates to the maximum value, 6.
- Implementation: `e2m1_grid()` and `quantize_e2m1(x)`.
- Self-check format: (a) a list of 8 values. (b) 6 numbers.

## Problem 2 (easy): The MXFP4 block scale factor (UE8M0)

The OCP MX format (the open microscaling standard) groups 32 elements into one block. It uses a `UE8M0` scale factor (8 unsigned exponent bits and 0 mantissa bits), so the scale factor is always a power of 2.

Let `amax` be the largest absolute value in the block. Then `scale = 2^(floor(log2 amax) − 2)`, where 2 is `⌊log2 6⌋`, the exponent of the largest E2M1 value (6).

When the block's `amax` is 10, find (a) the scale exponent and the scale. Then find (b) the value that you get when you quantize 10 and then restore it, and the absolute error, `|restored value − 10|`.

- Hint: Divide 10 by the scale, round the result to E2M1, and then multiply by the scale again.
- Implementation: `mx_scale_exponent(amax)` and `mxfp4_quantize_block(block)`.
- Self-check format: (exponent, restored value, error).

## Problem 3 (medium): NVFP4 with a UE4M3 scale factor and blocks of 16

NVFP4 uses blocks of 16 elements with a **UE4M3** scale factor (unsigned FP8 E4M3, bias 7, 3 mantissa bits, maximum value 448). The block scale factor is `scale = UE4M3(amax/6)`.

The real NVFP4 format also applies one FP32 tensor scale across the whole tensor (section 8.2 of Chapter 9). This problem uses only the block scale factor, with the tensor scale set to 1.

(a) Find the scale when amax = 10. (b) Compare the restored value of 10 and its absolute error with the results of Problem 2. (c) How do you handle a block of all zeros so that it does not produce NaN (not a number)?

- Hint: 10/6 = 1.6667 lies in the exponent-0 range, where the mantissa spacing is 1/8. Then 1.6667 / 0.125 = 13.33, which rounds to 13, so the UE4M3 scale factor is 13 × 0.125 = 1.625.
- Implementation: `round_e4m3(v)`, `nvfp4_block_scale(amax)`, `nvfp4_quantize_block(block)`, and `compare_mx_nvfp4(block)`.
- Self-check format: (scale, restored value, error), and the two `amax_err` values from `compare_mx_nvfp4`.

## Problem 4 (medium): Bits per element

Find the average number of bits per element, including the scale, for each of the following formats.

- MXFP8: E4M3 with 8 bits per element, blocks of 32 elements, and an 8-bit scale per block.
- MXFP4: E2M1 with 4 bits per element, blocks of 32 elements, and an 8-bit scale per block.
- NVFP4: E2M1 with 4 bits per element, blocks of 16 elements, and an 8-bit scale per block.

- Hint: Calculate `element bits (bit/element) + scale bits (bit/block) ÷ block size (elements/block)`.
- Implementation: `bits_per_element(elem_bits, block, scale_bits=8)`.
- Self-check format: Three averages of bits per element (bit/element).

## Problem 5 (hard): Size the TMEM

TMEM (Tensor Memory) is a memory that Blackwell SMs use only for matrix accumulators. Each SM has 128 lanes, 512 columns, and 4 B per cell.

(a) What is the total TMEM capacity per SM, in B/SM and in KiB/SM? (b) For a 128 × 192 FP32 accumulator, how many columns/CTA must you allocate with `tcgen05.alloc`? The count must be a power of 2, with a minimum of 32 columns/CTA. (c) How many accumulator buffers fit in TMEM at the same time for N = 128 and for N = 256? (d) Explain why two buffers matter for overlapping the epilogue (the final step that writes outputs out).

- Hint: An M × N FP32 accumulator uses M TMEM lanes and N TMEM columns. Here M = 128.
- Implementation: `tmem_total_bytes()`, `tmem_alloc_columns(n)`, and `max_acc_stages(n_tile)`.
- Self-check format: (a) an integer, (b) an integer, (c) two integers.

## Problem 6 (hard): WGMMA versus tcgen05: concepts and register pressure

(a) WGMMA is the Hopper matrix multiply instruction that works on a warpgroup (4 consecutive warps, or 128 threads). Each element of a 64 × 256 FP32 accumulator (4 B per element) takes one 32-bit register. How many registers/thread does this accumulator use with WGMMA, and how many registers/thread does it use with `tcgen05`, the Blackwell matrix instruction that one thread issues?

(b) Fill in a comparison table of the two instructions. Compare where the accumulator lives, who issues the instruction, how completion is signaled, where the A operand lives, and the width of M.

- Hint: With WGMMA, the 128 threads of the warpgroup share the accumulator in their registers. With tcgen05, one thread issues the instruction, and the result goes to TMEM.
- Implementation: `accumulator_regs_per_thread_wgmma(m, n)` and `wgmma_vs_tcgen05_facts()`.
- Self-check format: (a) an integer, (b) a nested dictionary.

## Problem 7 (hard): Coding tensor-wide NVFP4 quantization and error properties

Use `quantize_nvfp4_tensor(x)` to quantize and restore a 1-D tensor whose length is a multiple of 16. Check the following.

(a) The output has the same length as the input, and every block lies on the grid `scale × E2M1 grid`. (b) A block of zeros restores to zeros. (c) When you double the whole input, the restored values double exactly. This is scale proportionality.

Scale proportionality holds only when the maximum value of x is at most 2688, and you exclude the subnormal range. If amax is above 2688, the block scale saturates at 448, the maximum E4M3 value, and proportionality breaks. For (c), choose an input whose maximum is at most 1344.

- Hint: (c) holds because the UE4M3 scale factor also doubles (its exponent goes up by 1). This holds when you exclude the subnormal range and the maximum is at most 2688.
- Implementation: `quantize_nvfp4_tensor(x, block=16)`.
- Self-check format: Three boolean values.

---

## Practice problems

> These problems match `#ch08:p01`..`#ch08:p07` of Chapter 9 (`chapters/ch09.html`, 4 inline Quick Drills + 4 integrative Practice Problems). The step-by-step solutions ("Show solution") are in the chapter. Solve each problem on paper first, then check the numbers with the test below. `#ch08:p08` (NVFP4 with K = 96 on B300) is not in this set.

```
# Run from the book root
python -m pytest -q exercises/test_practice_ch08.py
```

### Practice 1 (★★): NVFP4 GEMM tile design meeting: fit the accumulator stages and the scale factors into 512 TMEM columns

This is a design meeting for an NVFP4 (block-scaled) GEMM tile. A senior engineer proposes a 128 × 256 tile with 2 accumulator stages, the same as the BF16 kernel.

A block-scaled MMA must also store its scale factors in TMEM. **SFA** and **SFB** are the block scale factors of the A tile and the B tile. For NVFP4 inputs with K tile depth `bK = 256` (section 3.2), SFA needs 16 columns/CTA and SFB needs 16 columns/CTA for each 128 elements of N.

The accumulator is 128 × N FP32. The `nCols` argument of `tcgen05.alloc` must be a power of 2 between 32 and 512 columns/CTA.

(a) How many columns (columns/CTA) does the senior engineer's plan need? Does it fit in 256 columns/CTA?

(b) Make a table for these four candidates: (1) N = 256 with 1 stage, (2) N = 192 with 2 stages, (3) N = 224 with 1 stage, and (4) N = 112 with 2 stages. Include the columns needed (columns/CTA), the actual allocation (`nCols`, columns/CTA), the waste (columns/CTA), and the number of CTAs/SM that TMEM alone allows.

(c) To fit the allocation in 256 columns/CTA, what is the largest N (a multiple of 8) with 2 stages? What is it with 1 stage?

(d) For the same data type, compare candidates (3), (4), and (1) with the metric `2·128·N / (128 + N)` (FLOP/element). This metric is proportional to the FLOP per byte loaded into shared memory (SMEM). Decide which design to measure first.

Check your answer: the step-by-step solution is in "Show solution" in Practice 1 of the chapter.

### Practice 2 (★★★): Half of the output rows are filled: the bug after moving the epilogue warps to 2, 3, 4, and 5

In the Blackwell GEMM kernel, the warp roles were originally: warp 0 is TMA (the Tensor Memory Accelerator, the hardware tile-copy engine), warp 1 is MMA, and warps 4 to 7 are the epilogue. A recent pull request moved the roles to reduce register pressure: warp 0 is TMA, warp 1 is MMA, and warps 2 to 5 are the epilogue.

Since then, the test fails. Some output rows contain garbage values or NaN, and other rows are empty. The epilogue code is below.

```python
# Roles: warp 0 = TMA, warp 1 = MMA, warps 2..5 = epilogue (before: 4..7)
copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), cutlass.Float32)
if warp_id >= 2 and warp_id <= 5:
    w = warp_id - 4                                          # <- copied from the old code
    for col in cutlass.range(0, 256, 8):
        # Low-level TMEM lane address: upper 16 bits = 32*w (uint32), lower 16 bits = col
        taddr = tmem_d + (cutlass.Uint32(32 * w) << 16) + col
        cute.copy(copy_atom, tmem_slice_at(taddr), r_frag)   # lowers to tcgen05.ld.32x32b.x8
        cute.arch.fence_view_async_tmem_load()               # lowers to tcgen05.wait::ld
        store_row_chunk(32 * w + lane_id, col, r_frag)       # row number = 32*w + lane
```

Questions.

(a) Which TMEM lane region can each epilogue warp access?

(b) In the code above, what are `w` and the first lane for warps 2, 3, 4, and 5? Which ones are legal, and which rows cannot be read?

(c) Fix the code. Which formula keeps the code safe if you move the warp roles again?

(d) To empty the 128 × 256 FP32 (4 B per element) accumulator, how many times does one warp call the TMEM read instruction (`tcgen05.ld`), and how many bytes (B/warp) does it read in total? What is the TMEM address of element (70, 5)? In the fixed code, which warp reads that element? In the buggy code, why can no warp read that element?

Check your answer: the step-by-step solution is in "Show solution" in Practice 2 of the chapter.

### Practice 3 (★★★): Long K gives wrong results: trace one enable-input-d flag by hand

This kernel extends the teaching skeleton from section 4 into a K loop. It uses BF16, a K tile depth of `bK = 64`, and `K_inst = 16` elements per MMA instruction, so `K = 4,096` gives 64 K tiles.

The test passes with one K tile (`K = 64`), but with `K = 4,096` the output differs from the CPU reference. The code is below.

```python
for tile in cutlass.range(k_tiles):                          # k_tiles = 64
    cute.arch.mbarrier_wait(full_bar[stage], phase)          # the A/B stage is full
    for k in cutlass.range(4, unroll_full=True):             # BK / K_inst = 4 times
        tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)      # <- (A)
        cute.gemm(tiled_mma, tCtAcc, tCrA[None, None, k, stage], tCrB[None, None, k, stage], tCtAcc)
    with cute.arch.elect_one():
        tcgen05.commit(empty_bar[stage])                     # release the stage
    stage = (stage + 1) % STAGES
    if stage == 0:
        phase ^= 1
```

Questions.

(a) How many MMA instructions does this loop issue in total? How many of them have the `accumulate` flag set to false (overwrite)? What is the correct count?

(b) For the small example `A = [1 2 3 4]`, `B = [5 6 7 8]ᵀ`, `bK = 2`, and `K_inst = 1`, find the final result D for four cases: (1) the correct flag, (2) the flag at (A), (3) always true (starting from the TMEM value 100), and (4) always false.

(c) Which part of the full K does the result at (A) include? For `K = 4,096`, what fraction of the full K is included?

(d) Fix the code correctly. In a persistent kernel, how do you handle the move to the next output tile?

Check your answer: the step-by-step solution is in "Show solution" in Practice 3 of the chapter.

### Practice 4 (★★★★): Choose the cluster shape: derive the multicast masks and arrival counts for 4 × 2 and 2 × 4 by hand

In a 2-CTA MMA kernel (`tcgen05.CtaGroup.TWO`, `atom = (2, 1)`), two neighboring CTAs form one pair and run one large MMA together. You must choose the cluster shape: either 4 × 2 (8 CTAs, `X = 4, Y = 2`) or 2 × 4 (`X = 2, Y = 4`). Section 6.3 of this chapter gives these rules for the multicast masks (bit masks that mark which CTAs receive the data), where `(x, y)` is a CTA's cluster coordinate.

- rank = x + X·y
- A mask: all CTAs with the same x
- B mask: CTAs with the same y and the same parity of x (each CTA of the pair loads half of B)
- MMA mask: CTAs where "x / 2 is the same or y is the same"
- Consumer arrival count: X/2 + Y/1 − 1 (for one consumer warpgroup)

You already checked that for a 4 × 4 cluster, CTA 0 gives 0x1111, 0x0005, 0x333f, and 5.

(a) For CTA 0 and CTA 5 in the 4 × 2 cluster, and for CTA 0 and CTA 3 in the 2 × 4 cluster, find the A mask, the B mask, the MMA mask, and the consumer arrival count.

(b) Check why the consumer arrival count has that value by counting the leader CTAs.

(c) Compare the number of CTAs that one TMA multicast reaches (for A and for B). Describe the trade-off of each cluster shape.

Check your answer: the step-by-step solution is in "Show solution" in Practice 4 of the chapter.

### Practice 5 (★★★★): Some ranges turn entirely to zero after switching to FP4: a post-mortem of block-scaled quantization

A team quantized KV activations to MXFP4 (blocks of 32 elements). Their report says that some ranges restore almost entirely to zero.

The test tensor has 64 values, in 4 blocks of 16 elements. The values are `base[i] = (i − 7.5) × 0.1` for i = 0 to 15. That is, the range is −0.75 to +0.75.

- Block 0 (elements 0 to 15): `base`.
- Block 1 (elements 16 to 31): `base`, except that element 3 (global index 19) is changed to 12.0. This is an outlier.
- Block 2 (elements 32 to 47): `base × 0.01`.
- Block 3 (elements 48 to 63): `base × 0.5`.

MXFP4 uses blocks of 32 elements with a UE8M0 scale factor, where `scale = 2^(⌊log₂ amax⌋ − 2)`. NVFP4 uses blocks of 16 elements with a UE4M3 scale factor. For NVFP4, use only the block scale factor, with the tensor scale set to 1, and apply the quantization rules from section 8.3 and from Problems 2 and 3.

(a) For the two MXFP4 blocks (elements 0 to 31 and 32 to 63), what are the scales? How many elements are restored to zero when they are not zero in the input?

(b) Find the same values for the four 16-element blocks of NVFP4.

(c) Compare the overall SQNR (signal-to-quantization-noise ratio, in dB, `10·log₁₀(mean x² ÷ MSE)`, where MSE is the mean squared error).

(d) Which format saves which range? Which range is still lost? What do you try next?

Check your answer: the step-by-step solution is in "Show solution" in Practice 5 of the chapter.

### Practice 6 (★★★★): One binary for B200 and B300: the sm_100a, sm_100f, sm_103a, and sm_103f build matrix

The inference service runs B200 (compute capability 10.0) and B300 (compute capability 10.3) together, using four kernels:

- Kernel A: a BF16 GEMM using only basic `tcgen05.mma`, which compiles for all four targets.
- Kernel B: an INT8 GEMM using `.kind::i8`, which works only with `sm_100a`.
- Kernel C: an NVFP4 GEMM with `K = 96`, which works only with `sm_103a`.
- Kernel D: an epilogue that finds `amax` with `tcgen05.ld.red`, supported on `sm_103a` and `sm_103f` among these targets.

An `a` (architecture-specific) cubin (compiled GPU binary) runs only on the exact same compute capability (cc). An `f` (family) cubin runs on the same architecture family at the same cc or a higher one. Answer the questions below for the four build targets (`sm_100a`, `sm_100f`, `sm_103a`, and `sm_103f`).

(a) Make a table of the GPUs that each of the four cubin targets runs on.

(b) For each of the four kernels on each of the two GPUs, find the usable targets. If there is none, write "none."

(c) The deployment log shows "no kernel image" on B300. Why does this happen when the build used only `sm_100a`?

(d) Which images do you put in one Python wheel (`.whl` package), and how does the runtime choose among them? How do you handle a combination that has no matching image?

Check your answer: the step-by-step solution is in "Show solution" in Practice 6 of the chapter.

### Practice 7 (★★★★★): How many stages fit in the same SMEM? Pipeline size and expect_tx for 1-CTA and 2-CTA modes

Design the pipeline of a Blackwell GEMM. Set the dynamic SMEM limit for one CTA to 227 KiB/CTA (232,448 B/CTA). Reserve the epilogue buffers separately: 2 buffers × 16,384 B per buffer = 32,768 B/CTA.

The output tile is BF16 (2 B per element), with `N = 256` and `bK = 64`. In 1-CTA mode, one CTA handles `M = 128`.

In 2-CTA mode (`tcgen05.CtaGroup.TWO`), a pair of CTAs shares `M = 256`, and each CTA loads an A tile of `128 × bK` and half of the B tile, `(N/2) × bK`. In both modes, the accumulator is 128 × 256 FP32 per CTA.

(a) How many bytes of SMEM does one stage use per CTA (B/CTA) in 1-CTA mode and in 2-CTA mode?

(b) How many stages fit in the space left after the epilogue buffers? What is the total SMEM use (B/CTA), and how much room is left (B/CTA)?

(c) What is the arithmetic intensity (AI, FLOP/B) per CTA, based on the SMEM loads?

(d) In 2-CTA mode, how many bytes (B/stage) must the leader CTA (CTA 0) declare with `expect_tx` for one stage? What happens if the leader CTA declares only its own share, which is 32,768 B/CTA?

(e) Solve the same questions again with FP8 (1 B per element).

Check your answer: the step-by-step solution is in "Show solution" in Practice 7 of the chapter.
