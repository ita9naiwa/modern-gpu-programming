# 07 · Warp addresses and sectors

## Python

Which warp writes `C[17, 2]` when the lane index selects the row? What changes when it selects the column?

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch07/lab.py
python3 labs/ch07/lab.py --pitch 4097
```

The output moves from warp 2, lane 17 to warp 17, lane 2. With 4,096 FP32 words per row, the second warp reads 32 adjacent words of B in four 32-byte sectors. Padding shifts row 3 by three words within its first sector. Only five words fit there, so the last three land in a fifth sector.

## CuTe Python

After [GPU setup](../README.md#gpu-setup), run [cute.py](cute.py). Each thread records the three offsets for both mappings. The host checks all 1,024 threads, then counts distinct sectors in the warp that owns `C[17, 2]`.

```bash
python3 labs/ch07/cute.py
```

For the first mapping, expect `(32, 1, 32)` for A, B and C at either pitch. For the second, padding changes `(1, 4, 4)` to `(1, 5, 5)`.

## Exercises

Try Problem 2 in [Problems](../../exercises/problems/ex07_gemm_tiling.md). Implement `tile_ai` in the [solution file](../../exercises/solutions/ex07_gemm_tiling.py). Why do steps 1 and 2 have the same arithmetic intensity in this model despite the different sector counts?

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex07_tile_ai
```

[Chapter 7](../../chapters/ch07.md)
