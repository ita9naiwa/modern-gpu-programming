# 12 · Shared memory layouts in CuTe

Transpose a 32 × 32 FP32 matrix. Put 13 at `x[5,7]` and −5 at `x[5,2]`. The output needs 13 at `y[7,5]`. How could a shared memory load put −5 there even after every lane has finished writing?

## Python

[lab.py](lab.py) labels the shared words with input coordinates. Predict where the writer puts (5, 7) and which input a reader using the plain layout would find at the original address. Run from the repository root.

```bash
python3 labs/ch12/lab.py
python3 labs/ch12/lab.py --shift 6
```

The plain word offset is `5 × 32 + 7 = 167`. With shift 5, the column becomes `7 ^ 5 = 2`, so the store lands at word 162, byte 648. A plain read of word 167 returns (5, 2), our −5. A matching read at word 162 recovers the 13.

With shift 6, the mask becomes `5 >> 1 = 2`. Now the 13 is in column `7 ^ 2 = 5`, word 165, byte 660. Rows 4 and 5 both use mask 2. Words 133 and 165 are distinct, so bank 5 needs two passes to serve the two lanes. Shift 5 needs only one pass for the whole column.

Can two blocks share enough input data to keep eight pairs of GEMM tiles in the space that held six? Run the standard-library [model](model.py).

```bash
python3 labs/ch12/model.py
```

In Part 1-C, compare K2a and K2b. Per block, `6 × 32,768` and `8 × 24,576` both give 196,608 bytes of input storage. The K2b barrier counts both blocks’ transfers for **one** stage, so it expects `2 × 24,576 = 49,152` bytes.

## CuTe Python

On a B300, follow the [GPU setup](../README.md#gpu-setup). Will the transpose still match PyTorch with the swizzle turned off on **both** sides?

```bash
python3 labs/ch12/model.py --gpu
```

Both K7 transposes must equal `x.T` exactly. K7 tests shift 5 and the plain layout. Shift 6 is a CPU experiment. The K1 check adds two 512 × 512 FP32 matrices and compares every entry with `a + b`.

Next, can a single compiled function compute `(a + b) * 2.5` for vectors of both 1,024 and 2,048 elements? Run [cute.py](cute.py).

```bash
python3 labs/ch12/cute.py
```

Both lengths are multiples of 128, so eight and sixteen whole blocks cover them. The scale is fixed at compile time. A length of 1,025 would still launch eight blocks with `n // 128` and leave the last result unwritten. The script also checks the manual tiled add and compares four ways to launch a vector add.

For a variation on `struct_smem_scale_kernel`, treat each 128-word shared array as four rows of 32. Set `slot = tidx ^ (tidx >> 5)` and use `slot` for every shared read and write of `sA` and `sB`. Keep global indices unchanged. Thread 37 now uses slot `37 ^ 1 = 36`. The writer and reader agree on each slot, so both input sizes should still give a maximum error below `1e-5`.

## Exercises

For Problem 2, implement `swizzle` and `column_read_ways`. Predict one scalar bank pass for shift 5 and two for shift 6, then check your functions.

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex12_swizzle_and_banks
```

[Problems](../../exercises/problems/ex12_cute_dsl_python.md) · [Solution](../../exercises/solutions/ex12_cute_dsl_python.py) · [Extra practice](../../exercises/problems/ex12_extra_practice.md) · [Chapter 12](../../chapters/ch12.md)
