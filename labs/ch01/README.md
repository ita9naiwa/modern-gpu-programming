# 01 · Roofline and bandwidth

Can a B300 add two arrays of 67,108,864 FP32 numbers in 90 µs?

## Python

Count the bytes for two reads and a write per element. Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch01/lab.py
python3 labs/ch01/lab.py --time-us 90
python3 labs/ch01/lab.py --time-us 90 --cached-pct 20
```

Moving all 805,306,368 bytes in 90 µs would take **8.95 TB/s**. If the cache supplies 20% of the reads, HBM still handles every write. Its required rate drops to **7.75 TB/s**. How many bytes could you save by caching every read?

## CuTe Python

On a B300 with the [GPU setup](../README.md#gpu-setup), find `saxpy_tile_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch01/cute.py
```

Trace thread 3 of block 0 with `BLOCK=256` and `UNROLL=4`. It updates positions 3, 259, 515 and 771. Recompute the printed SAXPY bandwidth using 12 bytes per element and the reported time. Why does the extra multiply leave the byte count unchanged?

## Exercises

In [Problems](../../exercises/problems/ex01_roofline_occupancy.md), solve Problem 1 for vector add and SAXPY. Implement `arithmetic_intensity` in your copy of the [solution](../../exercises/solutions/ex01_roofline_occupancy.py) and check both values.

```bash
python3 -m pytest -q exercises/test_part1.py::test_ex01_arithmetic_intensity
```

[Chapter 1](../../chapters/ch01.md)
