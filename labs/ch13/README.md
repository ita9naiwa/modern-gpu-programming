# 13 · Which thread owns an element?

A block of 256 threads shares a row of 4,096 elements. Place a 3 at column 257 and a 4 at column 32. Does a single warp see both nonzero values?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch13/lab.py
python3 labs/ch13/lab.py --layout contiguous
python3 labs/ch13/lab.py --layout contiguous --other-column 2048
```

With interleaved columns, warp 0 sees the 3 in column 257 and warp 1 sees the 4 in column 32. Using only warp 0 gives `3 / sqrt(9 / 4096) = 64`. Combining both sums gives 38.4. Trace how the contiguous layout hides the missing contribution until you move the 4 to column 2048.

## Audit the eight-value packs

Can the same bug disappear even when the two nonzero entries are 2,048 columns apart? Put the two values on opposite sides of a warp boundary. Then put both in thread 32 across two tiles.

```bash
python3 labs/ch13/lab.py --layout vector
python3 labs/ch13/lab.py --layout vector --other-column 2305
```

For column 257, the first command prints `warp alone 64, whole block 38.4`. The second prints 38.4 for both. Both values now belong to warp 1.

**Try column 544.** Run `--other-column 544` with each layout. Can the warp holding the 3 see the 4 in any of the three? Check [the three thread assignments](../../chapters/ch13.md#can-a-broken-rmsnorm-reduction-pass-a-test-rmsnorm-audit-unnumbered).

## CuTe Python

The [vector addition](cute.py) gives each thread just one element. After [GPU setup](../README.md#gpu-setup), run it on two vector lengths.

```bash
python3 labs/ch13/cute.py
```

Where does the last active thread land? For 50,000 elements, block 195 starts at 49,920. Thread 79 writes the final sum. The second input has exactly 4,096 full blocks.

## Exercises

For Practice 11, write `p11_shuffle_offsets` for a 32-lane warp and count the warp totals from a block of 256 threads.

```bash
python3 -m pytest -q exercises/test_practice_ch13.py::test_practice_ch13_p11_warp_sum_shuffles
```

Expect offsets `16, 8, 4, 2, 1` and eight totals. Lane 0 finishes with 528 for inputs 1 through 32.

[Problems](../../exercises/problems/ex13_python_native_cuda.md) · [Solution](../../exercises/solutions/practice_ch13.py) · [Chapter 13](../../chapters/ch13.md)
