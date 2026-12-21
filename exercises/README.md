# Exercises for Modern GPU Programming

Can adding two arrays of 67,108,864 numbers take just 130 microseconds? Each addition moves 12 bytes with FP32 inputs and output and no cached reads. At an assumed 8 TB/s, transferring about 805 MB alone takes at least 100.66 microseconds. The proposed time clears that bound. Check the last two lines of the first lab below.

Choose a [chapter lab](../labs/) and predict a result. Run `lab.py` on a CPU with Python 3.9 or later, then try a problem below. Each lab also includes a CuTe Python kernel for a [GPU](../labs/README.md#gpu-setup).

From the repository root, run `python3 labs/ch01/lab.py`. The throughput line should read `6.19 TB/s` for the proposed time.

For the tests, install NumPy and pytest once in a Python 3.10 or later environment.

```bash
python3 -m pip install 'numpy>=2,<3' 'pytest>=8,<10'
```

## Check the three kernels

The [guided labs](../labs/README.md#follow-three-kernels) include three sets of CPU tests. Run them in order and use a failing input to find the first wrong intermediate result.

```bash
python3 -m pytest -q exercises/test_rmsnorm_path.py
python3 -m pytest -q exercises/test_gemm_path.py
python3 -m pytest -q exercises/test_fa4_path.py
```

- [RMSNorm](test_rmsnorm_path.py) checks tail coverage, reduction ownership and BF16 rounding. Which input exposes a kernel that normalizes the unrounded sum?
- [GEMM](test_gemm_path.py) checks the store coordinates of all 128 threads in the warp-tiled kernel. Which two inputs occupy the same relative slot on consecutive 64-wide tiles?
- [FlashAttention-4](test_fa4_path.py) checks the mask and compares gradients with finite differences. What happens if a future key has the largest score?

## Try the first problem

In [Chapter 1’s first exercise](problems/ex01_roofline_occupancy.md), how much arithmetic do you get for each byte you move? Computing `c[i] = a[i] + b[i]` takes one addition. You read two FP32 values and write one, so the three transfers cost 12 bytes. That gives you **1/12 FLOP per byte**.

Now try `y[i] = a*x[i] + y[i]`. Assume the scalar `a` is already in a register. Which values do you still read and write? Count the multiply and the add separately. Write down both ratios before you open the [reference implementation](solutions/ex01_roofline_occupancy.py).

Check both ratios with the following test.

```bash
python3 -m pytest -q exercises/test_part1.py::test_ex01_arithmetic_intensity
```

Expect `1 passed` with the supplied solution. To check your own code, implement `arithmetic_intensity` in your copy of the solution and rerun the test. See the [assertions](test_part1.py) for the exact inputs.

## Find a set

The [workbook](../appendices/exercises.md) includes worked examples for each set. The core and practice links below open the Python solutions.

| Chapter | Problems | Worked example | Solutions | Lab |
|--:|:--|:--|:--|:--|
| [1](../chapters/ch01.md) | [ex01 · GPU Execution, Occupancy and the Roofline Model](problems/ex01_roofline_occupancy.md) | [Overlapping loads at 25% occupancy](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p03) | [Core](solutions/ex01_roofline_occupancy.py) · [Practice](solutions/practice_ch01.py) | [Lab](../labs/ch01/) |
| [2](../chapters/ch02.md) | [ex02 · CuTe Layout Algebra and Tensor Views](problems/ex02_cute_layout.md) | [Four layout operations on a 4×2 tile](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p03) | [Core](solutions/ex02_cute_layout.py) · [Practice](solutions/practice_ch02.py) | [Lab](../labs/ch02/) |
| [3](../chapters/ch03.md) | [ex03 · Memory Coalescing, Warp Collectives and Atomics](problems/ex03_coalescing_reduction.md) | [Reading one channel of an NHWC tensor](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p01) | [Core](solutions/ex03_coalescing_reduction.py) · [Practice](solutions/practice_ch03.py) | [Lab](../labs/ch03/) |
| [4](../chapters/ch04.md) | [ex04 · CuTe Python Compilation and Asynchronous Copies](problems/ex04_ptx_proxy.md) | [Reading vectorized SAXPY in PTX](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p02) | [Core](solutions/ex04_ptx_proxy.py) · [Practice](solutions/practice_ch04.py) | [Lab](../labs/ch04/) |
| [5](../chapters/ch05.md) | [ex05 · Kernel Profiling, Debugging and Determinism](problems/ex05_ncu_triage.md) | [What 83% DRAM throughput can hide](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:p03) | [Core](solutions/ex05_ncu_triage.py) · [Practice](solutions/practice_ch05.py) | [Lab](../labs/ch05/) |
| [6](../chapters/ch06.md) | [ex06 · Shared Memory Banks and XOR Swizzles](problems/ex06_swizzle_banks.md) | [Finding the bank index in an address](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p01) | [Core](solutions/ex06_swizzle_banks.py) · [Practice](solutions/practice_ch06.py) | [Lab](../labs/ch06/) |
| [7](../chapters/ch07.md) | [ex07 · GEMM Tiling and Tensor Core Optimization](problems/ex07_gemm_tiling.md) | [How many pipeline stages fit in SMEM?](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p01) | [Core](solutions/ex07_gemm_tiling.py) · [Practice](solutions/practice_ch07.py) | [Lab](../labs/ch07/) |
| [8](../chapters/ch08.md) | [ex08 · Asynchronous Pipelines with TMA and Warp Specialization](problems/ex08_mbarrier_pipeline.md) | [Tracing missing bytes in an mbarrier wait](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p03) | [Core](solutions/ex08_mbarrier_pipeline.py) · [Practice](solutions/practice_ch08.py) | [Lab](../labs/ch08/) |
| [9](../chapters/ch09.md) | [ex09 · Blackwell Tensor Cores, TMEM and tcgen05](problems/ex09_nvfp4_tmem.md) | [Fitting NVFP4 scales and accumulators into TMEM](https://ita9naiwa.github.io/gpu-bible/chapters/ch09.html#ch08:p01) | [Core](solutions/ex09_nvfp4_tmem.py) · [Practice](solutions/practice_ch09.py) | [Lab](../labs/ch09/) |
| [10](../chapters/ch10.md) | [ex10 · Kernel Fusion and RMSNorm in CuTe Python](problems/ex10_fusion_traffic.md) | [Counting the traffic from a single cast in RMSNorm](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p01) | [Core](solutions/ex10_fusion_traffic.py) · [Practice](solutions/practice_ch10.py) | [Lab](../labs/ch10/) |
| [11](../chapters/ch11.md) | [ex11 · Online Softmax and FlashAttention](problems/ex11_online_softmax.md) | [Finding a log-base error in split-KV attention](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p04) | [Core](solutions/ex11_online_softmax.py) · [Practice](solutions/practice_ch11.py) | [Lab](../labs/ch11/) |
| [12](../chapters/ch12.md) | [ex12 · CuTe DSL Compilation and PyTorch Integration](problems/ex12_cute_dsl_python.md) | [Counting TMEM columns](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p08) | [Core](solutions/ex12_cute_dsl_python.py) · [Practice](solutions/practice_ch12.py) | [Lab](../labs/ch12/) |
| [13](../chapters/ch13.md) | [ex13 · Python GPU Programming with Threads and Tiles](problems/ex13_python_native_cuda.md) | [Counting bytes per row of a fused kernel](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p01) | [Core](solutions/ex13_python_native_cuda.py) · [Practice](solutions/practice_ch13.py) | [Lab](../labs/ch13/) |
| [14](../chapters/ch14.md) | [ex14 · Multi-GPU Parallelism and LLM Serving](problems/ex14_parallelism_sizing.md) | [Choosing a ZeRO stage for a 60B model](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p02) | [Core](solutions/ex14_parallelism_sizing.py) · [Practice](solutions/practice_ch14.py) | [Lab](../labs/ch14/) |
| [15](../chapters/ch15.md) | [ex15 · MoE Routing and NVFP4 Grouped GEMM](problems/ex15_moe_nvfp4_grouped_gemm.md) | [Routed weights](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p01) | [Core](solutions/ex15_moe_nvfp4_grouped_gemm.py) · [Practice](solutions/practice_ch15.py) | [Lab](../labs/ch15/) |
| [16](../chapters/ch16.md) | [ex16 · Scheduling Persistent Megakernels with CLC and Stream-K](problems/ex16_megakernels_persistent_scheduling.md) | [Wave scheduling](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-1) | [Core](solutions/ex16_megakernels_persistent_scheduling.py) · [Practice](solutions/practice_ch16.py) | [Lab](../labs/ch16/) |
| [17](../chapters/ch17.md) | [ex17 · GPU Compiler Lowering from MLIR to SASS](problems/ex17_gpu_compiler_internals.md) | [NVPTX address spaces](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:prac1) | [Core](solutions/ex17_gpu_compiler_internals.py) · [Practice](solutions/practice_ch17.py) | [Lab](../labs/ch17/) |

## Extra practice

- Chapter 2 · [Layout algebra](problems/ex02_extra_practice.md) and [solutions](solutions/ex02_extra_solutions.md)
- Chapter 6 · [Shared memory banks](problems/ex06_extra_practice.md) and [solutions](solutions/ex06_extra_solutions.md)
- Chapter 12 · [Layouts and pipelines](problems/ex12_extra_practice.md) and [solutions](solutions/ex12_extra_solutions.md)

## Check another chapter

For the core problems in Chapters 1–6, use `test_part1.py`. For Chapters 7–12, use `test_part2.py`. Select the chapter with `-k`. For instance, the first two commands below check Chapters 2 and 7.

Each chapter also has a practice test. For Chapters 13–17 it checks both sets. Chapters 2, 6 and 12 have separate checks for extra practice.

```bash
python3 -m pytest -q exercises/test_part1.py -k ex02
python3 -m pytest -q exercises/test_part2.py -k ex07
python3 -m pytest -q exercises/test_practice_ch13.py
python3 -m pytest -q exercises/test_practice_ch02_extra.py
```

Run all the Python tests together. If you have [built the HTML](../README.md), this command also checks the rendered chapters and workbook links.

```bash
python3 -m pytest -q exercises
```

## Projects

Choose a [capstone](https://ita9naiwa.github.io/gpu-bible/exercises.html#three-capstone-projects) on B300 GEMM, fused attention or distributed training and serving. Separate measured rates from model assumptions. Use binary units for capacity and decimal units for throughput. Record the GPU, software versions and command with each measurement.
