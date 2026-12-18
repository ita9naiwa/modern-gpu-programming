# 12 · Shared memory layouts in CuTe

Where does a swizzled store put cell (5, 7) of a 32 × 32 FP32 tile?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch12/lab.py
python3 labs/ch12/lab.py --shift 6
```

The plain word offset is `5 × 32 + 7 = 167`. With shift 5, the column becomes `7 ^ 5 = 2`, so the store lands at word 162, byte 648. With shift 6, the mask becomes `5 >> 1 = 2`. Predict the new address and explain why rows 4 and 5 now use the same bank for column 7.

## CuTe Python

On a B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch12/cute.py
```

In `struct_smem_scale_kernel`, treat each 128-word shared array as four rows of 32. Set `slot = tidx ^ (tidx >> 5)` and use `slot` for every shared read and write of `sA` and `sB`. Keep global indices unchanged. The writer and reader agree on each slot, so both input sizes should still give a maximum error below `1e-5`.

## Exercises

For Problem 2, implement `swizzle` and `column_read_ways`. Check the number of scalar bank passes for both shifts.

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex12_swizzle_and_banks
```

[Problems](../../exercises/problems/ex12_cute_dsl_python.md) · [Solution](../../exercises/solutions/ex12_cute_dsl_python.py) · [Extra practice](../../exercises/problems/ex12_extra_practice.md) · [Chapter 12](../../chapters/ch12.md)
