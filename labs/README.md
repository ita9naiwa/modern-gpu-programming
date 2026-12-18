# Modern GPU Programming Labs

Pick a chapter and predict the result before running the Python example. Each guide links the calculation, the CuTe kernel and the exercise tests. Run commands from the repository root.

```bash
python3 labs/ch02/lab.py
python3 labs/ch02/lab.py --stride 1
```

Find the third value read by thread 3. Why does it move from slot 13 to slot 14?

| Chapter | Python | CuTe Python | Exercises |
|---|---|---|---|
| [01 · Roofline and bandwidth](ch01/) | [lab.py](ch01/lab.py) | [cute.py](ch01/cute.py) | [Problems](../exercises/problems/ex01_roofline_occupancy.md) |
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

Chapter 7 uses the bundled [NVIDIA GEMM implementation](ch07/cute_blackwell_dense_gemm.py) for the final step. Keep it beside `cute.py`.
