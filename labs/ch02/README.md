# 02 · CuTe complement and thread–value layouts

Copy a row containing 100 through 123 in order. Each of six threads reads four values and writes them to the same positions in another buffer. If thread 0 takes slots 0, 2, 4 and 6, thread 1 can fill the gaps at 1, 3, 5 and 7. Repeat at 8 and 16. The six starts are `[0, 1, 8, 9, 16, 17]`. Which four values belong to thread 3?

## Python

Start with stride 2. Predict how the starting positions change at stride 1, then run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch02/lab.py
python3 labs/ch02/lab.py --stride 1
python3 labs/ch02/lab.py --pitch 5
```

At stride 2, thread 3 starts at 9 and adds `[0, 2, 4, 6]`. It reads slots 9, 11, **13** and 15. In our input those hold 109, 111, **113** and 115. The program prints slot numbers. At stride 1 it starts at 12, so the third read becomes **14**. In the separate warp example, explain why a pitch of five words puts lane 1 at byte 20 and rules out a 16-byte aligned load.

## Find the four outputs of lane 13

In a 16×8 accumulator, which register holds row 11, column 3? Run [the layout model](model.py) from the repository root and look at its last example.

```bash
python3 labs/ch02/model.py
```

The last four coordinates are `(3, 2), (3, 3), (11, 2), (11, 3)` in register order. The fourth is `c3`. In `mma_lane_layouts`, compare the two products with two and three tile rows. With two rows the swapped modes both have shape 2 and stride 0.

## CuTe Python

Can the GPU recover the last of the six starts from just the four-position pattern and the row length? For this optional check on a B300 with the [GPU setup](../README.md#gpu-setup), find `verify_algebra_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch02/cute.py
```

Read the printed complement `(2,3):(1,8)` as two starts per group and three groups. Check that coordinate `(1,2)` gives `1 + 2 × 8 = 17`, the last start in the CPU trace and the value written to `gOut[2]`.

The check prints `[42, 28, 17, 22, 9]`. The next entry after 17 uses a different storage layout. Thread 5 starts at logical index 17 and its second position adds 2. The original layout maps index 19 to physical slot **22**. In [the chapter](../../chapters/ch02.md#logical-divide-and-logical-product-ch05divide) the logical product reaches that same slot from a start of 18 and a step of 4.

## Exercises

In [Problems](../../exercises/problems/ex02_cute_layout.md), solve Problem 5. Implement `complement` in your copy of the [solution](../../exercises/solutions/ex02_cute_layout.py). Check that each offset appears exactly once when you pair the tile with its complement.

```bash
python3 -m pytest -q exercises/test_part1.py::test_ex02_complement
```

[Extra practice](../../exercises/problems/ex02_extra_practice.md) · [Chapter 2](../../chapters/ch02.md)
