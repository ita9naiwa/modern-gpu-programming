# Modern GPU Programming Labs

## Follow three kernels

Start with [two tokens through one attention head](ch01/#trace-two-tokens). The first output must stay fixed when only the second token changes. Now look inside that first token.

Change `[3, 0, 0, 0, 0]` to `[3, 0, 0, 0, 4]`. The mean of the squares rises from 1.8 to 5, so dividing the 3 by the root mean square gives a smaller answer. Expect `2.23607` and then `1.34164` with the small offset used in [Chapter 1](ch01/#change-one-number).

Run from the repository root. The first two kernels have CPU examples that use only the Python standard library. For attention and the tests, set up the [Python environment](#python).

| Guide | CPU | B300 after [setup](#gpu-setup) |
|---|---|---|
| [RMSNorm](ch01/#change-one-number) | `python3 labs/ch01/one_row.py` | `python3 labs/ch10/rmsnorm.py` |
| [GEMM](ch07/) | `python3 labs/ch07/trace.py --k 128` | `python3 labs/ch07/gemm.py --probe` |
| [Tensor Cores and TMEM](ch11/#start-with-the-short-causal-forward-pass) | `python3 labs/ch11/trace.py --score 9` | `python3 labs/ch11/fa4_simple.py` |
| [Optimized FA4 and backward](ch11/#run-flashattention-4-on-b300) | `python3 labs/ch11/trace.py` | `python3 labs/ch11/fa4.py --probe` |

1. For RMSNorm, compare the first output with and without the 4. Then use the [six-stage lab](ch10/) to see how the work moves between threads at width 33.
2. For `C = A @ B`, find `C[17,2] = 30 + 14`. Remove `--k 128`. In the faulty version the third tile replaces 14 with 0. The correct sum stays at 44. Use `--size 2048 --bench` in the GPU driver for the matched FP32 outputs.
3. For causal attention, key 130 cannot change query 129. Check its zero gradients, then repeat without `--score 9`. The reference used for exponentials can now remain at 3. Check the output, the log sum and each gradient. The [FA4 setup](ch11/#run-flashattention-4-on-b300) adds the upstream kernel package.

Do the three calculations also hold on boundary cases? These tests check the CPU models, including incomplete rows and masked keys.

```bash
python3 -m pytest -q exercises/test_rmsnorm_path.py exercises/test_gemm_path.py exercises/test_fa4_path.py
```

## Chapter reference

Where does thread 3 get its third value if we change the spacing between loads? Each guide links the calculation, the CuTe kernel and the exercise tests.

```bash
python3 labs/ch02/lab.py
python3 labs/ch02/lab.py --stride 1
```

Look for `Thread 3, position 2`. Its start moves from 9 to 12, and its third value moves from $9+2×2=13$ to $12+2×1=14$.

| Chapter | Python | CuTe Python | Exercises |
|---|---|---|---|
| [01 · RMSNorm and bandwidth](ch01/) | [one_row.py](ch01/one_row.py) · [lab.py](ch01/lab.py) | [cute.py](ch01/cute.py) | [Problems](../exercises/problems/ex01_roofline_occupancy.md) |
| [02 · CuTe complement and thread–value layouts](ch02/) | [lab.py](ch02/lab.py) | [cute.py](ch02/cute.py) | [Problems](../exercises/problems/ex02_cute_layout.md) |
| [03 · Memory coalescing](ch03/) | [lab.py](ch03/lab.py) | [cute.py](ch03/cute.py) | [Problems](../exercises/problems/ex03_coalescing_reduction.md) |
| [04 · Asynchronous copy groups](ch04/) | [lab.py](ch04/lab.py) | [cute.py](ch04/cute.py) | [Problems](../exercises/problems/ex04_ptx_proxy.md) |
| [05 · FP32 atomic addition and reproducibility](ch05/) | [lab.py](ch05/lab.py) | [cute.py](ch05/cute.py) | [Problems](../exercises/problems/ex05_ncu_triage.md) |
| [06 · Shared memory bank conflicts](ch06/) | [lab.py](ch06/lab.py) | [cute.py](ch06/cute.py) | [Problems](../exercises/problems/ex06_swizzle_banks.md) |
| [07 · GEMM thread mapping](ch07/) | [lab.py](ch07/lab.py) | [cute.py](ch07/cute.py) | [Problems](../exercises/problems/ex07_gemm_tiling.md) |
| [08 · TMA barrier completion](ch08/) | [lab.py](ch08/lab.py) | [cute.py](ch08/cute.py) | [Problems](../exercises/problems/ex08_mbarrier_pipeline.md) |
| [09 · Blackwell MMA accumulation](ch09/) | [lab.py](ch09/lab.py) | [cute.py](ch09/cute.py) | [Problems](../exercises/problems/ex09_nvfp4_tmem.md) |
| [10 · Fused residual add and RMSNorm](ch10/) | [lab.py](ch10/lab.py) | [cute.py](ch10/cute.py) | [Problems](../exercises/problems/ex10_fusion_traffic.md) |
| [11 · Online softmax](ch11/) | [lab.py](ch11/lab.py) | [cute.py](ch11/cute.py) | [Problems](../exercises/problems/ex11_online_softmax.md) |
| [12 · Shared memory layouts in CuTe](ch12/) | [lab.py](ch12/lab.py) | [cute.py](ch12/cute.py) | [Problems](../exercises/problems/ex12_cute_dsl_python.md) |
| [13 · RMSNorm across warps](ch13/) | [lab.py](ch13/lab.py) | [cute.py](ch13/cute.py) | [Problems](../exercises/problems/ex13_python_native_cuda.md) |
| [14 · Ring all-reduce and communication overlap](ch14/) | [lab.py](ch14/lab.py) | [cute.py](ch14/cute.py) | [Problems](../exercises/problems/ex14_parallelism_sizing.md) |
| [15 · MoE routing and expert padding](ch15/) | [lab.py](ch15/lab.py) | [cute.py](ch15/cute.py) | [Problems](../exercises/problems/ex15_moe_nvfp4_grouped_gemm.md) |
| [16 · Stream-K and work stealing](ch16/) | [lab.py](ch16/lab.py) | [cute.py](ch16/cute.py) | [Problems](../exercises/problems/ex16_megakernels_persistent_scheduling.md) |
| [17 · Copy width and thread ownership](ch17/) | [lab.py](ch17/lab.py) | [cute.py](ch17/cute.py) | [Problems](../exercises/problems/ex17_gpu_compiler_internals.md) |

## Python

Each `lab.py` needs only Python 3.9 or newer. To check your [solutions](../exercises/README.md), use Python 3.10 or newer with NumPy and pytest.

```bash
python3 -m pip install 'numpy>=2,<3' pytest
python3 -m pytest -q exercises/test_part1.py::test_ex02_complement
python3 -m pytest -q exercises
```

Some chapters also include a `model.py` that works through a longer calculation using the same Python environment as the exercises. Try `python3 labs/ch11/model.py` to check the online softmax.

## GPU setup

The `cute.py` programs target NVIDIA B300 (SM103). Use a Linux CUDA 13 environment with CUDA-enabled PyTorch, CUDA Python bindings and the CUDA Toolkit tools on your path. Some chapters use TVM FFI for PyTorch tensors.

```bash
python3 -m pip install 'nvidia-cutlass-dsl[cu13]==4.9.0' apache-tvm-ffi numpy
python3 labs/ch02/cute.py
```

Keep the files in their chapter directories. [RMSNorm](ch10/rmsnorm.py) imports the fused kernel and timer from its own `cute.py`. [GEMM](ch07/gemm.py) uses its own `cute.py` and the bundled [NVIDIA GEMM implementation](ch07/cute_blackwell_dense_gemm.py) for step 10. [FA4](ch11/fa4.py) calls `flash_attn.cute` from the [pinned package](ch11/#run-flashattention-4-on-b300). Each guide gives the commands used for the measurements.
