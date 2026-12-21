# 13 · RMSNorm across warps

A fused layer saves `h = BF16(x + r)` and uses that same row for RMSNorm. Take 4,096 entries with `h[257] = 3`, `h[32] = 4` and zeros elsewhere. With unit weights and zero epsilon, expect `3 / sqrt((9 + 16) / 4096) = 38.4` before rounding. When can one warp compute that answer by itself?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch13/lab.py
python3 labs/ch13/lab.py --layout contiguous
python3 labs/ch13/lab.py --layout contiguous --other-column 2048
```

With interleaved columns, warp 0 sees the 3 in column 257 and warp 1 sees the 4 in column 32. Using only warp 0 gives `3 / sqrt(9 / 4096) = 64`. Combining both sums gives 38.4. Trace how the contiguous layout hides the missing contribution until you move the 4 to column 2048.

## Audit the eight-value packs

Can the same bug disappear even when the two nonzero entries are 2,048 columns apart? Use the layout from the [RMSNorm lab](../ch10/). Put the two values on opposite sides of a warp boundary. Then put both in thread 32 across two tiles.

```bash
python3 labs/ch13/lab.py --layout vector
python3 labs/ch13/lab.py --layout vector --other-column 2305
python3 labs/ch10/trace.py --stage vector --width 4096 --first 257 --other 2305
```

For column 257, the first command prints `warp alone 64, whole block 38.4`. The second prints 38.4 for both. This CPU model sets epsilon to zero. The last command uses `1e-6`, so it prints `38.39685466 -> BF16 38.5`. Both models put 25 in shared slot 1 after the move.

**Try column 544.** Run `--other-column 544` with each layout. Can the warp holding the 3 see the 4 in any of the three? Check [the three thread assignments](../../chapters/ch13.md#can-a-broken-rmsnorm-reduction-pass-a-test-rmsnorm-audit-unnumbered).

## CuTe Python

Does changing who owns column 257 change either result? On a B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch13/cute.py
```

In `add_rmsnorm_cute_kernel`, change both column calculations from `k * 256 + t` to `t * 16 + k`. Keep the barrier and all eight `warp_sums` entries. Check that the residual still matches exactly and that the normalized output stays within the BF16 tolerance. Compare the timings with the first-pass sector counts from Python.

## Exercises

For Practice 11, write `p11_shuffle_offsets` for a 32-lane warp and count the warp totals from a block of 256 threads.

```bash
python3 -m pytest -q exercises/test_practice_ch13.py::test_practice_ch13_p11_warp_sum_shuffles
```

Expect offsets `16, 8, 4, 2, 1` and eight totals. Lane 0 finishes with 528 for inputs 1 through 32.

[Problems](../../exercises/problems/ex13_python_native_cuda.md) · [Solution](../../exercises/solutions/practice_ch13.py) · [Chapter 13](../../chapters/ch13.md)
