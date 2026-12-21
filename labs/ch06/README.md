# 06 · Shared memory bank conflicts

A transpose must copy `x[2, 0] = 17` to `y[0, 2]`. Can we make the column read cheaper while preserving the 16-byte alignment a matrix multiply needs? Try reading the first four floats of each row. Each of 32 lanes handles one row.

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch06/lab.py
python3 labs/ch06/lab.py --pitch 132
python3 labs/ch06/lab.py --pitch 144
python3 labs/ch06/lab.py --xor
```

At 132 bytes, lane 1 starts in bank `(132 // 4) % 32 = 1`. Each scalar instruction now needs one wavefront, but byte 132 breaks 16-byte alignment. At 144 bytes, the first eight lanes start in banks `0, 4, …, 28`. The 16-byte vector load drops from 32 passes to four. XOR gives the same count at the original 128-byte pitch by rearranging whole vectors inside each row.

## CuTe Python

Does the reader find the same value when it counts bytes instead of elements? On a B300, follow the [GPU setup](../README.md#gpu-setup) and find `swizzle_offset_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch06/cute.py
```

Trace cell `(5, 18)` in the FP16 tile. Its linear offset is `5 × 64 + 18 = 338` elements. XOR with `5 << 3` gives 378. Check that section `[C]` reports the same location in both units, 378 elements and 756 bytes.

## Exercises

Try Problem 5 in [Problems](../../exercises/problems/ex06_swizzle_banks.md). Implement `ldmatrix_phase_degree` in the [solution file](../../exercises/solutions/ex06_swizzle_banks.py) and test all eight chunks.

```bash
python3 -m pytest -q exercises/test_part1.py::test_ex06_swizzle_removes_conflicts
```

[Extra practice](../../exercises/problems/ex06_extra_practice.md) · [Chapter 6](../../chapters/ch06.md)
