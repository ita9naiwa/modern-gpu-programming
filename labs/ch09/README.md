# 09 · Blackwell MMA accumulation

Two K tiles contribute 17 and 53 to one output. Which instruction should overwrite the accumulator?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch09/lab.py
python3 labs/ch09/lab.py --k 64
python3 labs/ch09/lab.py --tile-k 128
```

At positions 64–79, the inner index `kblk` returns to zero. Resetting then discards 17 and leaves 53. The correct result is 70. In the last two runs, both rules agree. Explain why one run gives 17 and the other gives 70.

## CuTe Python

On a B300, follow the [GPU setup](../README.md#gpu-setup) and trace `tcgen05.Field.ACCUMULATE` in `TmemLifecycleGemm.kernel` in [cute.py](cute.py).

```bash
python3 labs/ch09/cute.py
```

At `K=1024`, count how often each version clears the flag for one output. The correct version clears it once. The `bug_accum` version clears it 16 times, once per 64 positions. Check that `CORRECT` reports zero wrong elements and `BUG(accum kblk!=0)` reports a nonzero count.

## Exercises

Try Practice 3 in [Problems](../../exercises/problems/ex09_nvfp4_tmem.md). Implement `accumulate_flags` in the [solution file](../../exercises/solutions/practice_ch09.py) for two tiles with two instructions each, then generalize to 64 tiles.

```bash
python3 -m pytest -q exercises/test_practice_ch09.py::test_practice_ch09_accumulate_flags
```

[Chapter 9](../../chapters/ch09.md)
