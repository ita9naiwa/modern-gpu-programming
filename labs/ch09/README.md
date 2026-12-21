# 09 · Blackwell MMA accumulation

In `C = A @ B`, row 70 of A has values 1, 2, 3 and 4 at positions 0, 1, 64 and 65. Column 5 of B has 5, 6, 7 and 8 at the same positions. Fill the remaining positions with zeros.

```python
first = 1*5 + 2*6
second = 3*7 + 4*8
assert first + second == 70
```

The kernel processes 64 positions per tile and 16 per instruction. If `C[70, 5]` is 53, which of the eight instructions threw away the first 17?

## Python

Run [lab.py](lab.py) from the repository root. The first command traces both sums. The other two tests keep a single tile by changing either the input length or the tile size. Which one still includes all four products?

```bash
python3 labs/ch09/lab.py
python3 labs/ch09/lab.py --k 64
python3 labs/ch09/lab.py --tile-k 128
```

At positions 64–79 in the first run, the fifth instruction has `k_tile=1`, but the inner index `kblk` returns to zero. Resetting then discards 17 and leaves 53. The correct result is 70. In the last two runs, both rules agree. Shortening the input removes the second 53. Widening the tile keeps it, and `kblk=4` now adds it to 17.

## CuTe Python

The GPU lab multiplies two 1024 × 1024 arrays of small integer values stored as FP16. It stores the second input with K contiguous, so the reference is `A.float() @ B.float().T`. Each output needs 16 tiles. Does a mistaken reset affect every row equally, or do half the rows keep their initial value of −12,345?

On a B300, follow the [GPU setup](../README.md#gpu-setup) and trace `tcgen05.Field.ACCUMULATE` in `TmemLifecycleGemm.kernel` in [cute.py](cute.py).

```bash
python3 labs/ch09/cute.py
```

At `K=1024`, count how often each version clears the flag for one output. The correct version clears it once. The `bug_accum` version clears it 16 times, once per 64 positions. Check that `CORRECT` reports zero wrong elements and `BUG(accum kblk!=0)` reports a nonzero count. The separate `BUG(warps2..5 w=warp-4)` case skips rows 64–127 of each tile. That leaves 524,288 wrong entries. Using `warp % 4` lets the four reader warps write every row.

## Block scaling on a CPU

Does the hardware formula give the same product as multiplying the decoded inputs? [model.py](model.py) simulates both with NumPy.

```bash
python3 labs/ch09/model.py
```

Test 4 compares these two answers, then compares to the original unrounded product. A small first error checks the arithmetic. The second error includes the cost of rounding.

## Exercises

Try Practice 3 in [Problems](../../exercises/problems/ex09_nvfp4_tmem.md). Implement `accumulate_flags` in the [solution file](../../exercises/solutions/practice_ch09.py) for two tiles with two instructions each, then generalize to 64 tiles.

```bash
python3 -m pytest -q exercises/test_practice_ch09.py::test_practice_ch09_accumulate_flags
```

[Chapter 9](../../chapters/ch09.md)
