# 07 · GEMM thread mapping

Which warp writes `C[17, 2]` when the lane index selects the row? What changes when it selects the column?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch07/lab.py
python3 labs/ch07/lab.py --pitch 4097
```

The output moves from warp 2, lane 17 to warp 17, lane 2. With 4,096 FP32 words per row, the second warp reads 32 adjacent words of B in four 32-byte sectors. Padding shifts row 3 by three words within its first sector. Only five words fit there, so the last three land in a fifth sector.

## CuTe Python

On a B300, follow the [GPU setup](../README.md#gpu-setup) with `ptxas` on your path. Compare `sgemm_naive_kernel` and `sgemm_coalesced_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch07/cute.py
```

At `N=4096`, compare the median times of `1_naive` and `2_coalesced`. The mapping changes, but both kernels must keep `max_err` below 0.01 against the FP32 reference. Only step 10 needs the bundled NVIDIA [Blackwell GEMM](cute_blackwell_dense_gemm.py) beside `cute.py`.

## Exercises

Try Problem 2 in [Problems](../../exercises/problems/ex07_gemm_tiling.md). Implement `tile_ai` in the [solution file](../../exercises/solutions/ex07_gemm_tiling.py). Why do steps 1 and 2 have the same arithmetic intensity in this model despite the different sector counts?

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex07_tile_ai
```

[Chapter 7](../../chapters/ch07.md)
