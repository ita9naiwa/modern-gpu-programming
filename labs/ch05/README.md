# 05 · FP32 atomic addition and reproducibility

Copy the first column of `[(2, 8, 9), (3, 6, 0), (17, 4, 5)]`. You get `[2, 3, 17]` and the sum is 22. Now replace the three values with `[16777216, 1, 1]`. Can every atomic update succeed and still produce two different sums?

## Python

Start at zero. Add 2²⁴ first, then the two ones. Try the opposite order. The model in [lab.py](lab.py) rounds to FP32 after every update. Run it from the repository root. Row `k` counts the ones that arrived before 2²⁴.

```bash
python3 labs/ch05/lab.py
python3 labs/ch05/lab.py --ones 1
python3 labs/ch05/lab.py --ones 16
```

At 2²⁴ the next larger FP32 value is two units away. Adding one lands on a tie that rounds back to **16,777,216**. If both ones arrive first, the final sum is **16,777,218**. With just one unit update, both orders give the same error of −1. With sixteen, compare `k = 0` and `k = 2`. After two ones, 2²⁴ + 2 is exact, then the next one rounds the sum up to 2²⁴ + 4. The thirteen remaining updates round away. You should find five distinct sums across the 17 orders.

## CuTe Python

Does the sum repeat when the input is a million random values? The optional GPU run compares `sum_atomic_kernel` with `sum_block_tree_kernel` in [cute.py](cute.py) on a B300 with the [GPU setup](../README.md#gpu-setup).

```bash
python3 labs/ch05/cute.py
```

Find the `[determinism]` row. Across 30 runs on the same input, the fixed tree and its CPU reduction should give one bit pattern. Count how many the atomic sum produces. Compare the tree value with the FP64 reference to check its accuracy separately.

The same run compares two ways to read the particle coordinates. In `[aos_vs_soa]` look for `mismatches=0`. A full warp reading one FP32 coordinate per particle touches twelve aligned 32-byte sectors in the original layout and four in the packed column. Both copies write four sectors. Compare the times directly. To compare useful GB/s, halve the displayed AoS rate because it counts all requested sector bytes. The timing excludes the initial repacking.

## Exercises

In [Problems](../../exercises/problems/ex05_ncu_triage.md), solve Practice 6(c). Implement `arrival_order_sweep` in your copy of the [solution](../../exercises/solutions/practice_ch05.py). Check all 17 positions of the large term against the `--ones 16` trace.

```bash
python3 -m pytest -q exercises/test_practice_ch05.py::test_practice_ch05_p6_order_sweep
```

[Chapter 5](../../chapters/ch05.md)
