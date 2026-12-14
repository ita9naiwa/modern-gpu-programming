# Exercises for Modern GPU Programming

The [workbook](https://ita9naiwa.github.io/gpu-bible/exercises.html) follows the book’s reading order. File names retain the original set numbers so that imports and test commands keep working. For example, Chapter 2 uses `ex05`.

Start with a calculation or a small input. Write down the expected result, implement the function named in the problem and run the tests. For a faulty kernel, give the smallest input that exposes the fault. The reference solutions use Python and NumPy on the CPU. Some of the related labs require a GPU.

## Run the checks

From the repository root, with NumPy and pytest installed, run the following commands. Building HTML first includes checks of the rendered exercises. Keep `labs/` next to `exercises/` so the extra tests can import the CPU references.

```bash
make html
python3 -m pytest -q exercises
python3 -m pytest -q exercises/test_part1.py -k ex05
python3 -m pytest -q exercises/test_practice_ch05_extra.py
```

## Find a set

| Chapter | Problems | Worked example | Solutions | Lab |
|--:|:--|:--|:--|:--|
| [1](../chapters/ch01.md) | [ex01 · How GPUs Run Kernels](problems/ex01_roofline_occupancy.md) | [Overlapping loads at 25% occupancy](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p03) | [Core](solutions/ex01_roofline_occupancy.py) · [Practice](solutions/practice_ch01.py) | [Lab](../labs/ch01_roofline_bench.py) |
| [2](../chapters/ch02.md) | [ex05 · CuTe Layouts and Tensor Views](problems/ex05_cute_layout.md) | [Four layout operations on a 4×2 tile](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p03) | [Core](solutions/ex05_cute_layout.py) · [Practice](solutions/practice_ch05.py) | [Lab](../labs/ch05_cute_layout_cpu.py) |
| [3](../chapters/ch03.md) | [ex02 · Memory Coalescing and Warp Collectives](problems/ex02_coalescing_reduction.md) | [Reading one channel of an NHWC tensor](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p01) | [Core](solutions/ex02_coalescing_reduction.py) · [Practice](solutions/practice_ch02.py) | [Lab](../labs/ch02_cuda_core_patterns.cu) |
| [4](../chapters/ch04.md) | [ex03 · From CuTe Python to Machine Code](problems/ex03_ptx_proxy.md) | [Reading vectorized SAXPY in PTX](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p02) | [Core](solutions/ex03_ptx_proxy.py) · [Practice](solutions/practice_ch03.py) | [Lab](../labs/ch03_ptx_inline_fence.cu) |
| [5](../chapters/ch05.md) | [ex11 · Profiling and Debugging Kernels](problems/ex11_ncu_triage.md) | [What 83% DRAM throughput can hide](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:p03) | [Core](solutions/ex11_ncu_triage.py) · [Practice](solutions/practice_ch11.py) | [Lab](../labs/ch11_ncu_profile_playbook.sh) |
| [6](../chapters/ch06.md) | [ex06 · Shared Memory Banks and Swizzles](problems/ex06_swizzle_banks.md) | [Finding the bank index in an address](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p01) | [Core](solutions/ex06_swizzle_banks.py) · [Practice](solutions/practice_ch06.py) | [Lab](../labs/ch06_swizzle_verifier.py) |
| [7](../chapters/ch07.md) | [ex04 · Optimizing GEMM](problems/ex04_gemm_tiling.md) | [How many pipeline stages fit in SMEM?](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p01) | [Core](solutions/ex04_gemm_tiling.py) · [Practice](solutions/practice_ch04.py) | [Lab](../labs/ch04_gemm_ladder.cu) |
| [8](../chapters/ch08.md) | [ex07 · Building Asynchronous Pipelines](problems/ex07_mbarrier_pipeline.md) | [Tracing missing bytes in an mbarrier wait](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p03) | [Core](solutions/ex07_mbarrier_pipeline.py) · [Practice](solutions/practice_ch07.py) | [Lab](../labs/ch07_mbarrier_pipeline_sim.py) |
| [9](../chapters/ch09.md) | [ex08 · Programming Blackwell Tensor Cores](problems/ex08_nvfp4_tmem.md) | [Fitting NVFP4 scales and accumulators into TMEM](https://ita9naiwa.github.io/gpu-bible/chapters/ch09.html#ch08:p01) | [Core](solutions/ex08_nvfp4_tmem.py) · [Practice](solutions/practice_ch08.py) | [Lab](../labs/ch08_blackwell_nvfp4_tcgen05.py) |
| [10](../chapters/ch10.md) | [ex10 · Kernel Fusion with PyTorch and Triton](problems/ex10_fusion_traffic.md) | [Counting the traffic from a single cast in RMSNorm](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p01) | [Core](solutions/ex10_fusion_traffic.py) · [Practice](solutions/practice_ch10.py) | [Lab](../labs/ch10_fused_rmsnorm_triton.py) |
| [11](../chapters/ch11.md) | [ex09 · FlashAttention and Block Sparsity](problems/ex09_online_softmax.md) | [Finding a log-base error in split-KV attention](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p04) | [Core](solutions/ex09_online_softmax.py) · [Practice](solutions/practice_ch09.py) | [Lab](../labs/ch09_flash_attention_triton.py) |
| [12](../chapters/ch12.md) | [ex13 · Integrating CuTe Kernels with PyTorch](problems/ex13_cute_dsl_python.md) | [Counting TMEM columns](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p08) | [Core](solutions/ex13_cute_dsl_python.py) · [Practice](solutions/practice_ch13.py) | [Lab](../labs/ch13_cute_dsl_python.py) |
| [13](../chapters/ch13.md) | [ex14 · GPU Programming Models in Python](problems/ex14_python_native_cuda.md) | [Counting bytes per row of a fused kernel](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p01) | [Core](solutions/ex14_python_native_cuda.py) · [Practice](solutions/practice_ch14.py) | [Lab](../labs/ch14_python_native_cuda.py) |
| [14](../chapters/ch14.md) | [ex12 · Multi-GPU Scaling and LLM Serving](problems/ex12_parallelism_sizing.md) | [Choosing a ZeRO stage for a 60B model](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p02) | [Core](solutions/ex12_parallelism_sizing.py) · [Practice](solutions/practice_ch12.py) | [Lab](../labs/ch12_parallelism_estimator.py) |
| [15](../chapters/ch15.md) | [ex15 · Grouped GEMM for Mixture-of-Experts](problems/ex15_moe_nvfp4_grouped_gemm.md) | [Routed weights](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p01) | [Core](solutions/ex15_moe_nvfp4_grouped_gemm.py) · [Practice](solutions/practice_ch15.py) | [Lab](../labs/ch15) |
| [16](../chapters/ch16.md) | [ex16 · Scheduling Persistent Megakernels](problems/ex16_megakernels_persistent_scheduling.md) | [Wave scheduling](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-1) | [Core](solutions/ex16_megakernels_persistent_scheduling.py) · [Practice](solutions/practice_ch16.py) | [Lab](../labs/ch16) |
| [17](../chapters/ch17.md) | [ex17 · Inside GPU Compilers](problems/ex17_gpu_compiler_internals.md) | [NVPTX address spaces](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac1) | [Core](solutions/ex17_gpu_compiler_internals.py) · [Practice](solutions/practice_ch17.py) | [Lab](../labs/ch17) |

## Extra practice

- Chapter 2 · [Layout algebra](problems/ex05_extra_practice.md) and [solutions](solutions/ex05_extra_solutions.md)
- Chapter 6 · [Shared memory banks](problems/ex06_extra_practice.md) and [solutions](solutions/ex06_extra_solutions.md)
- Chapter 12 · [Layouts and pipelines](problems/ex13_extra_practice.md) and [solutions](solutions/ex13_extra_solutions.md)

## Projects

Choose a [capstone](https://ita9naiwa.github.io/gpu-bible/exercises.html#three-capstone-projects) on B300 GEMM, fused attention or distributed training and serving. Separate measured rates from model assumptions. Use binary units for capacity and decimal units for throughput. Record the GPU, software versions and command with each measurement.
