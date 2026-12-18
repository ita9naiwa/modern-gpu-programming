# 13 · RMSNorm across warps

When can one warp compute the correct scale for column 257 by itself?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch13/lab.py
python3 labs/ch13/lab.py --layout contiguous
python3 labs/ch13/lab.py --layout contiguous --other-column 2048
```

With interleaved columns, warp 0 sees the 3 in column 257 and warp 1 sees the 4 in column 32. Using only warp 0 gives `3 / sqrt(9 / 4096) = 64`. Combining both sums gives 38.4. Trace how the contiguous layout hides the missing contribution until you move the 4 to column 2048.

## CuTe Python

On a B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch13/cute.py
```

In `add_rmsnorm_cute_kernel`, change both column calculations from `k * 256 + t` to `t * 16 + k`. Keep the barrier and all eight `warp_sums` entries. Check that the residual still matches exactly and that the normalized output stays within the BF16 tolerance. Compare the timings with the first-pass sector counts from Python.

## Exercises

For Practice 11, write `p11_shuffle_offsets` for a 32-lane warp and count the warp totals from a block of 256 threads.

```bash
python3 -m pytest -q exercises/test_practice_ch13.py::test_practice_ch13_p11_warp_sum_shuffles
```

[Problems](../../exercises/problems/ex13_python_native_cuda.md) · [Solution](../../exercises/solutions/practice_ch13.py) · [Chapter 13](../../chapters/ch13.md)
