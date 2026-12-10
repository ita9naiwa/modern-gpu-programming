# Modern GPU Programming: Exercises (ex01–ex14)

Each chapter has a set of three parts: a **problem file**, a **solution module**, and **tests**. The English sets ex01 to ex14 cover the same topics as the Korean edition. Chapters 5, 6, and 13 have extra practice sets, listed below.

All problems are arithmetic and rule models that run on the CPU. None of them needs a GPU. The primary GPU is the B300 (SM103). Its vendor values (for example 8 TB/s and 2,250 TFLOP/s) and its measured values (for example 6,720.7 GB/s and 1,770.6 TFLOP/s) come from chapter 1 and the constants table. Each problem names the value it uses. The H100 and A100 values appear only in explicit comparisons, where the problem names the GPU. No set uses an H100 value as a B300 value. The test file `test_b300_constants.py` checks this rule.

The browser hub page is `../exercises.html`. It has a worked example for each set, a progress checklist, a rubric, and three capstone projects.

## Folder structure

```
exercises/
├── README.md                       this file
├── problems/exNN_<slug>.md         problems (English). 6–8 core problems each (hand calculation, bug finding, coding, with hints and a self-check format)
│                                   + the '## Practice problems' section (chapter NN; the exercise numbers are listed in the file)
│                                   + extra practice files for chapters 5, 6, and 13: ex05_extra_practice.md, ex06_extra_practice.md, ex13_extra_practice.md
├── solutions/exNN_<slug>.py        reference solutions for the core problems (plain Python/NumPy, one function per problem; the derivations are in comments and docstrings)
├── solutions/practice_chNN.py      calculation modules for the practice problems of chapter NN (mostly the standard library; practice_ch02/08/09/10 use NumPy)
├── solutions/ex05_extra_solutions.md, ex06_extra_solutions.md, ex13_extra_solutions.md   worked solutions for the extra practice files
├── test_part1.py                   tests for the core problems ex01–ex06 (55 tests)
├── test_part2.py                   tests for the core problems ex07–ex12 (39 tests)
├── test_solutions.py               6 cross-checks of the whole set (file existence, imports, tests per set, the part-file split, links in exercises.html). It does not import part1 or part2
├── test_practice_chNN.py           tests for the practice problems of chapter NN
├── test_practice_ch05_extra.py     107 tests for the extra chapter 5 practice problems
├── test_practice_ch06_extra.py     11 tests for the extra chapter 6 practice problems
├── test_practice_ch13_extra.py     21 tests for the extra chapter 13 practice problems
└── test_b300_constants.py          3 guard tests: no H100 value as a B300 value (the scan fails on a planted value)
```

## How to work through one set

1. Open `problems/exNN_*.md` and solve it **on paper** by hand. If you get stuck, read only the *hint* for that problem.
2. Read the worked solution of the matching chapter practice first. The table below names it for each set. Its "Show solution" block works every step with the numbers and says why each step is needed. Then check your answer against the functions in `solutions/exNN_*.py`. The "Implementation:" line of each problem gives the function name.
3. Hide the solution module, write the functions with the same names yourself, and run the tests.
4. If a set has `buggy_*` variants, explain which inputs make them give wrong results.
5. Mark the set as done in the checklist on `../exercises.html`. The checklist is saved only in the browser's localStorage.

### Worked solution to read at step 2

Each anchor opens the "Show solution" block of one chapter practice. Read it before the Python function of the set.

| Set | Chapter practice (worked solution) | Practice topic |
|---|---|---|
| ex01_roofline_occupancy | [Chapter 1, Practice 3](../chapters/ch01_gpu_hardware_roofline.html#practice-p3) | Registers and occupancy, and loads in flight (Little's law) |
| ex02_coalescing_reduction | [Chapter 2, Practice 1](../chapters/ch02_cuda_core_patterns.html#practice-p1) | One channel from an NHWC tensor: sector counts |
| ex03_ptx_proxy | [Chapter 3, Practice 2](../chapters/ch03_ptx_sass_memory_model.html#practice-p2) | Reading a vectorized SAXPY in PTX |
| ex04_gemm_tiling | [Chapter 4, Quick Drill 2](../chapters/ch04_gemm_optimization_ladder.html#ch04:p01) | Pipeline stage count and the SMEM limit |
| ex05_cute_layout | [Chapter 5, Practice 5](../chapters/ch05_cute_layout_algebra.html#practice) | Coalesce, composition, complement, and divide |
| ex06_swizzle_banks | [Chapter 6, Practice 1](../chapters/ch06_smem_banks_swizzling.html#practice-p1) | The bank of each address, from its bits |
| ex07_mbarrier_pipeline | [Chapter 7, Practice 3](../chapters/ch07_hopper_tma_mbarrier_pipeline.html#ex-practice-ch07-p3) | The mbarrier ledger: expect_tx and a hang |
| ex08_nvfp4_tmem | [Chapter 8, Practice 1](../chapters/ch08_blackwell_tcgen05_tmem_dsl.html#practice-p1) | TMEM columns for accumulators and scale factors |
| ex09_online_softmax | [Chapter 9, Practice 4](../chapters/ch09_flash_attention_sparse.html#practice-p4) | The log base of LSE in a split-KV merge |
| ex10_fusion_traffic | [Chapter 10, Practice 1](../chapters/ch10_triton_inductor_fusion.html#practice-p1) | The HBM cost of one float() line |
| ex11_ncu_triage | [Chapter 11, Practice 3](../chapters/ch11_profiling_debugging_determinism.html#practice-p3) | Reading one ncu report |
| ex12_parallelism_sizing | [Chapter 12, Practice 2](../chapters/ch12_distributed_systems_capstone.html#practice-p2) | Choosing a ZeRO stage before an OOM |
| ex13_cute_dsl_python | [Chapter 13, Quick Drill 4](../chapters/ch13_cute_dsl_python.html#tmem-numbers) | Counting TMEM columns for an allocation |
| ex14_python_native_cuda | [Chapter 14, Practice 1](../chapters/ch14_python_native_cuda_cutile.html#practice-p1) | Bytes moved by one row of the fused kernel |

## Commands (run from the book root)

Add `-p no:cacheprovider` so that pytest does not write a cache folder into the book.

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider exercises                    # all exercise tests
python -m pytest -q -p no:cacheprovider exercises/test_part1.py                                 # core problems ex01–ex06 (55 tests)
python -m pytest -q -p no:cacheprovider exercises/test_part2.py                                 # core problems ex07–ex12 (39 tests)
python -m pytest -q -p no:cacheprovider exercises/test_solutions.py                             # cross-check of the whole set (6 tests)
python -m pytest -q -p no:cacheprovider exercises/test_practice_ch01.py                         # chapter 1 practice problems (16 tests)
python -m pytest -q -p no:cacheprovider exercises/test_practice_ch06_extra.py                  # extra chapter 6 practice (11 tests)
python -m pytest -q -p no:cacheprovider exercises/test_b300_constants.py                        # B300 guard (3 tests)
python -m pytest -q -p no:cacheprovider exercises/test_part1.py -k ex05                         # one set only
```

The core problem tests for ex01–ex12 total 94 tests. `test_solutions.py` skips these 94 tests. It checks only the whole set.
Run the practice tests one `test_practice_chNN.py` file at a time. A run of the whole `exercises` directory includes all of them.

You need Python 3.10 to 3.13 with NumPy 2.x. The tests were run with Python 3.10.12 and NumPy 2.x. You can also run the tests inside `exercises/` (`cd exercises && python -m pytest -q test_solutions.py`). The tests add `solutions/` to `sys.path` based on `__file__`. The `*_extra` tests import the CPU labs from `labs/` (they add `../labs` to `sys.path`). Keep `exercises/` and `labs/` side by side. The exit code is 0 only when every test passes.

## Chapter to set map

| Set | Topics | Chapter | Lab | GIF |
|---|---|---|---|---|
| ex01_roofline_occupancy | Arithmetic intensity, ridge point, occupancy, Little's law | ch01 | labs/ch01_roofline_bench.py | 03_roofline_gemm_ladder |
| ex02_coalescing_reduction | Sector and line counts, shuffle reduction, scan | ch02 | labs/ch02_cuda_core_patterns.cu | 01_warp_coalescing |
| ex03_ptx_proxy | PTX state spaces, reading SASS, generic vs async proxy fence | ch03 | labs/ch03_ptx_inline_fence.cu | 02_ptx_async_proxy |
| ex04_gemm_tiling | Tile SMEM, registers, AI, wave quantization, tiled GEMM | ch04 | labs/ch04_gemm_ladder.cu | 03_roofline_gemm_ladder |
| ex05_cute_layout | colex, layout evaluation, coalesce/composition/complement/divide/product | ch05 | labs/ch05_cute_layout_cpu.py | 04_cute_layout_mapping |
| ex06_swizzle_banks | Banks, conflict degree, padding vs `Swizzle<B,M,S>` | ch06 | labs/ch06_swizzle_verifier.py | 05_smem_swizzle_banks |
| ex07_mbarrier_pipeline | Stage and phase, tx-count, deadlock/race, pipeline time | ch07 | labs/ch07_mbarrier_pipeline_sim.py | 06_tma_mbarrier_pipeline |
| ex08_nvfp4_tmem | E2M1, MXFP4/NVFP4 scales, TMEM size, WGMMA vs tcgen05 | ch08 | labs/ch08_blackwell_nvfp4_tcgen05.py | 07_blackwell_tmem_2cta |
| ex09_online_softmax | Online softmax, streaming attention, causal tiles, logsumexp | ch09 | labs/ch09_flash_attention_triton.py | 08_flash_attention_online |
| ex10_fusion_traffic | HBM traffic of fusion, speedup, compute- and launch-bound counterexamples | ch10 | labs/ch10_fused_rmsnorm_triton.py | 09_triton_fusion_hbm |
| ex11_ncu_triage | ncu metric classification, occupancy limits, stall to fix, determinism audit | ch11 | labs/ch11_ncu_profile_playbook.sh | (reuses warp_coalescing from ch02) |
| ex12_parallelism_sizing | ZeRO memory, ring all-reduce, TP/PP/EP/CP communication, overlap, configuration search | ch12 | labs/ch12_parallelism_estimator.py | 10_multi_gpu_allreduce_overlap |
| ex13_cute_dsl_python | CuTe DSL kernels: layouts, TMEM columns, NVFP4 roofline points, dlpack overhead, ncu triage | ch13 | labs/ch13_cute_dsl_python.py | - |
| ex05_extra_practice | Six extra chapter 5 drills (hand layout algebra, TV layout) | ch05 | labs/ch05_cute_layout_cpu.py | - |
| ex14_python_native_cuda | Bytes and FLOP/B of fused add + RMSNorm, GEMM stage SMEM, tool chooser scoring, tile padding | ch14 | labs/ch14_python_native_cuda.py | - |
| ex06_extra_practice | Extra chapter 6 drills (banks, swizzle, conflict degree) | ch06 | labs/ch06_swizzle_verifier.py | - |
| ex13_extra_practice | Sixteen extra chapter 13 drills (layout, stage count, expect_tx, predication) | ch13 | labs/ch13_cute_dsl_python.py | - |

The chapter files are in `../chapters/chNN_*.html`. The GIFs are in `../assets/gifs/`.

## Capstone

Section 6 of `../exercises.html` has the specifications for three projects. (1: a Hopper-class GEMM and CuTe kernel. 2: a FlashAttention-style fused attention kernel and a profiling report. 3: a study of a multi-GPU training and inference system.) Each one has goals, milestones, deliverables, pass criteria, and the chapters to read. The status of each project is recorded in the checklist as `cap1` to `cap3`.

## Reading the numbers

- *Assumptions* such as link efficiency 0.8, launch overhead of 5 µs, and the ncu thresholds are adjustable. Each problem file shows them at the top.
- This workbook never presents a value that was not measured as if it were measured. The same rule applies to the capstone reports.
- Capacities use binary units (KiB, MiB, GiB). Rates use SI units (GB/s, TB/s, TFLOP/s, GHz).
