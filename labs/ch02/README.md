# 02 · CuTe complement and thread–value layouts

If six threads copy 24 values, which four offsets belong to thread 3?

## Python

Start with stride 2. Predict how the starting positions change at stride 1, then run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch02/lab.py
python3 labs/ch02/lab.py --stride 1
python3 labs/ch02/lab.py --pitch 5
```

At stride 2, thread 3 starts at 9 and adds `[0, 2, 4, 6]`. Its third read is **13**. At stride 1 it starts at 12, so the third read becomes **14**. In the separate warp example, explain why a pitch of five words puts lane 1 at byte 20 and rules out a 16-byte aligned load.

## CuTe Python

On a B300 with the [GPU setup](../README.md#gpu-setup), find `verify_algebra_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch02/cute.py
```

Read the printed complement `(2,3):(1,8)` as two choices of starting lane and three groups. Check that coordinate `(1,2)` gives `1 + 2 × 8 = 17`, the last start in the CPU trace and the value written to `gOut[2]`.

## Exercises

In [Problems](../../exercises/problems/ex02_cute_layout.md), solve Problem 5. Implement `complement` in your copy of the [solution](../../exercises/solutions/ex02_cute_layout.py). Check that each offset appears exactly once when you pair the tile with its complement.

```bash
python3 -m pytest -q exercises/test_part1.py::test_ex02_complement
```

[Extra practice](../../exercises/problems/ex02_extra_practice.md) · [Chapter 2](../../chapters/ch02.md)
