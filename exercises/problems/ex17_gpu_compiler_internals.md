# ex17 · Chapter 17 · Inside GPU compilers

For each numbered address space, record the memory region, the pointer width and the load instruction. Use the same three columns when you inspect a disassembly.

> [Chapter 17 · NVPTX address spaces](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac1)

[Chapter 17](../../chapters/ch17.md) · [Lab](../../labs/ch17/) · [Core solutions](../solutions/ex17_gpu_compiler_internals.py) · [Practice solutions](../solutions/practice_ch17.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_practice_ch17.py`.

Use Python and NumPy to model each compiler decision. The instruction words, register counts and costs are inputs to the exercises. The practice module contains the twelve functions, and the core module supplies their shared routines.

## Problem 1: NVPTX Address Spaces & Pointer Widths (★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac1)

Implement function `p1_nvptx_addrspaces()` to classify address spaces 0, 1 and 3 through 7 under SM103 `shortptr` by PTX state space, pointer width, and SASS load instruction.

## Problem 2: Decoding SM103 SASS Control Words by Hand (★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac2)

Implement function `p2_decode_four_word1()` to extract `stall`, `!yield`, `wrtdb`, `readb`, `watdb`, and `reuse` from 64-bit `word1` hex values supplied in `practice_ch17.py`.

## Problem 3: GF(2) Linear Layout Tier Classification (★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac3)

Implement function `p3_gf2_tier_classification()` to compute $C = L_{\text{dst}}^{-1} L_{\text{src}} \pmod 2$ on a `16 x 16` (`4`-warp) tile and classify into Tier 0/1, Tier 2 (`SHFL.BFLY`), or Tier 3 (`STS.128 -> BAR.SYNC -> LDSM`).

## Problem 4: A register budget for three CTAs (★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac4)

Implement function `p4_maxnreg_for_3_ctas_per_sm(threads_per_cta)` to find the largest register allocation per thread that fits three 256-thread CTAs on one SM. Assume 65,536 registers per SM and 256-register allocation units per warp. Compare occupancy at 80 and 88 registers per thread.

## Problem 5: CuTe TMEM Layout Stride Derivation (★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac5)

Implement function `p5_cute_tmem_address(lane, col)` to evaluate `!cute.memref<f32, tmem, "(128,256):(65536,1)">` at `(lane = 95, col = 192)` and prove `(lane << 16) | col` equivalence.

## Problem 6: Missing Divisibility Attribute & Scalarized Loads (★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac6)

Implement function `p6_divisibility_vector_width(divisibility_elems, elem_bytes)` to model contiguous BF16 loads when the guaranteed alignment drops from 16 elements to 1. Cap the load width at 16 B. How many elements can each thread load, and which instruction would match the width?

## Problem 7: Moving a load out of a loop (★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac7)

In a loop of 32 iterations, a generic pointer may alias the destination, forcing one load per iteration. With disjoint address spaces the load can move outside the loop. Implement `p7_addrspacecast_damage(iterations=32, fixed_cost=8, load_cost=1)` to count loads, compute both costs and find their ratio. How does the fixed cost affect the speedup?

## Problem 8: Accounting for 2D Shared & Tensor Memory Allocation (★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac8)

Implement function `p8_2d_smem_tmem_packing()` to pack four SMEM intervals (`<= 232,448 B`) and three TMEM intervals (`<= 512` cols) using 2D liveness packing.

## Problem 9: Epilogue Register Spike: `LDTM.x128` vs Chunked TMA Store (★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac9)

Implement function `p9_epilogue_ldtm_vs_tma()` to compare monolithic `128 x 256` `LDTM.x128` + Tier-3 `convert_layout` (`4` passes of `16 KiB`, `170` GPRs) against chunked `LDTM.x32` + `UTMASTG` (`39` GPRs).

## Problem 10: Comparing register pressure across three designs (★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac10)

Three RMSNorm designs use these pairs of (registers per thread, threads per CTA) — A (64, 128), B (77, 128), C (255, 256). Use the register budget from Problem 4 with up to 64 resident warps and 32 CTAs per SM. Assume shared memory fits. Implement `p10_register_occupancy()` to report rounded register counts, resident CTAs and theoretical occupancy for each design. What else would you need to predict latency?

## Problem 11: Coding: SM103 SASS Scoreboard & Hazard Linter (★★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac11)

Implement function `p11_scoreboard_linter_demo()` to parse the four 128-bit instruction records in `practice_ch17.py` and resolve `SB0..SB5` producer-consumer wait events.

## Problem 12: A running row maximum (★★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac12)

Implement `p12_chunked_row_max(tile, chunk_cols=32)` in Python with NumPy. Read a finite 2D FP32 tile in column slices and combine their per-row maxima as you go. Compare with `tile.max(axis=1)` for shapes `(128, 256)` and `(128, 257)`. Include an all-negative row and put a maximum in the final column. Which test catches an accumulator initialized to zero? Which catches a dropped final slice?
