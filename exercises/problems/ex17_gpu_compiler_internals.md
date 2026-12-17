# ex17 · Chapter 17 · Inside GPU compilers

For each numbered address space, record the memory region, the pointer width and the load instruction. Use the same three columns when you inspect a disassembly.

> [Chapter 17 · NVPTX address spaces](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac1)

The [practice module](../solutions/practice_ch17.py) contains the twelve functions named below. The [core module](../solutions/ex17_gpu_compiler_internals.py) supplies the shared routines. Both run on the CPU with Python and NumPy. Run the checks from the repository root.

```bash
python3 -m pytest -q exercises/test_practice_ch17.py
```

## Problem 1: NVPTX Address Spaces & Pointer Widths (★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac1)

Implement function `p1_nvptx_addrspaces()` to classify `addrspace(0)` through `addrspace(7)` under SM103 `shortptr` by PTX state space, pointer width, and SASS load instruction.

## Problem 2: Decoding SM103 SASS Control Words by Hand (★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac2)

Implement function `p2_decode_four_word1()` to extract `stall`, `!yield`, `wrtdb`, `readb`, `watdb`, and `reuse` from 64-bit `word1` hex values in `cuobjdump -sass`.

## Problem 3: GF(2) Linear Layout Tier Classification (★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac3)

Implement function `p3_gf2_tier_classification()` to compute $C = L_{\text{dst}}^{-1} L_{\text{src}} \pmod 2$ on a `16 x 16` (`4`-warp) tile and classify into Tier 0/1, Tier 2 (`SHFL.BFLY`), or Tier 3 (`STS.128 -> BAR.SYNC -> LDSM`).

## Problem 4: Why `-maxrregcount` Was Ignored (★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac4)

Implement function `p4_maxnreg_for_3_ctas_per_sm(threads_per_cta)` to identify `.reqntid` precedence over `ptxas -maxrregcount` and choose `.maxnreg` for 3 CTAs/SM (`256` threads/CTA) on B300.

## Problem 5: CuTe TMEM Layout Stride Derivation (★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac5)

Implement function `p5_cute_tmem_address(lane, col)` to evaluate `!cute.memref<f32, tmem, "(128,256):(65536,1)">` at `(lane = 95, col = 192)` and prove `(lane << 16) | col` equivalence.

## Problem 6: Missing Divisibility Attribute & Scalarized Loads (★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac6)

Implement function `p6_divisibility_vector_width(divisibility_elems, elem_bytes)` to compute vector width and SASS load instruction when `tt.divisibility` drops from `16` to `1` on BF16 tensors.

## Problem 7: Tracing `addrspacecast` Optimization Damage in `opt -O3` (★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac7)

Implement function `p7_addrspacecast_damage()` to diagnose why merging `.global` and `.shared` pointers blocks LICM and emits `cvta` + `LD.E`/`ST.E`.

## Problem 8: Accounting for 2D Shared & Tensor Memory Allocation (★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac8)

Implement function `p8_2d_smem_tmem_packing()` to pack four SMEM intervals (`<= 232,448 B`) and three TMEM intervals (`<= 512` cols) using 2D liveness packing.

## Problem 9: Epilogue Register Spike: `LDTM.x128` vs Chunked TMA Store (★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac9)

Implement function `p9_epilogue_ldtm_vs_tma()` to compare monolithic `128 x 256` `LDTM.x128` + Tier-3 `convert_layout` (`4` passes of `16 KiB`, `170` GPRs) against chunked `LDTM.x32` + `UTMASTG` (`39` GPRs).

## Problem 10: Comparing Triton, CuTe DSL, and cuTile from `cuobjdump -res-usage` (★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac10)

Implement function `p10_anonymized_compiler_triage()` to match three anonymized B300 RMSNorm binaries to their compiler stacks and identify the limiting pass.

## Problem 11: Coding: SM103 SASS Scoreboard & Hazard Linter (★★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac11)

Implement function `p11_scoreboard_linter_demo()` to parse `cuobjdump -sass` 128-bit instructions and resolve `SB0..SB5` producer-consumer wait events.

## Problem 12: Surgical TTGIR Override Lab (★★★★)

[Problem details and worked solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac12)

Implement function `p12_ttgir_override_checklist()` to replace unfused `ttng.tmem_load + tt.reduce(max)` with `ttng.tmem_load {redOp = #ttng.redOp<max>}` via `CUDAOptions(ir_override=...)` to emit SM103 `LDTM.STAT`.
