# 01 · From two tokens to one RMSNorm row

## Trace two tokens

If the last feature changes sign, which output can change? The [whole attention head](one_head.py) normalizes two rows, projects them into queries, keys and values, then computes a weighted average for each token. Run it from the repository root with plain Python.

```bash
python3 labs/ch01/one_head.py
```

The last number of token 1 changes from 5 to −5. The first output stays at `3.13049` because token 0 can use only its own value. The second changes from `2.68328` to `0.44721`. Its query is zero, so both visible values get equal weight. In the function `causal_attention`, try replacing both slices with `k` and `v`. The first output will now change from `2.55300` to `3.10637`. Restore the slices to keep the mask.

## Change one number

What does `rmsnorm([3, 0, 0, 0, 4])` return? Square and add the five entries to get 25. Divide by 5, add 0.000001 and take the square root. Dividing every input by that number gives `[1.34164, 0, 0, 0, 1.78885]` to five decimal places. All the column weights here are 1.

If the last input becomes zero, what changes at the first position? The optional [one_row.py](one_row.py) prints just that position. Run it from the repository root. It needs only Python.

```bash
python3 labs/ch01/one_row.py
```

```text
[3, 0, 0, 0, 0]  ->  y[0] = 2.23607
[3, 0, 0, 0, 4]  ->  y[0] = 1.34164
```

The 4 adds 16 to the sum of squares. Both rows contain five values, so the mean square rises from 1.8 to 5. That makes the scale smaller. Try replacing the 4 with −4. The square is still 16, so the first output stays 1.34164. Only the last output changes sign.

<a name="01--roofline-and-bandwidth"></a>

## Count the bytes in a vector addition

Can a B300 add two arrays of 67,108,864 FP32 numbers in 90 µs?

### Python

Count the bytes for two reads and a write per element. Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch01/lab.py
python3 labs/ch01/lab.py --time-us 90
python3 labs/ch01/lab.py --time-us 90 --cached-pct 20
```

Moving all 805,306,368 bytes in 90 µs would take **8.95 TB/s**. If the cache supplies 20% of the reads, HBM still handles every write. Its required rate drops to **7.75 TB/s**. Caching every read would remove 536,870,912 bytes from this HBM estimate. The output write alone costs 268,435,456 bytes.

<a name="cute-python"></a>

### Optional CuTe Python timing

The scaled add updates `y[i] = 2.5 * x[i] + y[i]`. Does that extra multiply change the bytes per answer? On a B300 with the [GPU setup](../README.md#gpu-setup), find `saxpy_tile_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch01/cute.py
```

Trace thread 3 of block 0 with `BLOCK=256` and `UNROLL=4`. It updates positions 3, 259, 515 and 771. Recompute the printed SAXPY bandwidth using 12 bytes per element and the reported time. The constant 2.5 comes from a kernel argument. The two arrays still supply two four-byte reads and one four-byte write per result.

## Exercises

In [Problems](../../exercises/problems/ex01_roofline_occupancy.md), solve Problem 1 for vector add and SAXPY. Implement `arithmetic_intensity` in your copy of the [solution](../../exercises/solutions/ex01_roofline_occupancy.py) and check both values.

```bash
python3 -m pytest -q exercises/test_part1.py::test_ex01_arithmetic_intensity
```

[Chapter 1](../../chapters/ch01.md)
