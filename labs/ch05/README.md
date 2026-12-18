# 05 · FP32 atomic addition and reproducibility

Can every atomic update succeed and still produce two different sums?

## Python

Add two ones and 2²⁴ in different orders. Round to FP32 after every update, then run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch05/lab.py
python3 labs/ch05/lab.py --ones 1
python3 labs/ch05/lab.py --ones 16
```

At 2²⁴ the next larger FP32 value is two units away. Adding one lands on a tie that rounds back to **16,777,216**. If both ones arrive first, the final sum is **16,777,218**. With just one unit update, why do both orders give the same error?

## CuTe Python

On a B300 with the [GPU setup](../README.md#gpu-setup), compare `sum_atomic_kernel` with `sum_block_tree_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch05/cute.py
```

Find the `[determinism]` row. Across 30 runs on the same input, the fixed tree and its CPU reduction should give one bit pattern. Count how many the atomic sum produces. Compare the tree value with the FP64 reference to check its accuracy separately.

## Exercises

In [Problems](../../exercises/problems/ex05_ncu_triage.md), solve Practice 6(c). Implement `arrival_order_sweep` in your copy of the [solution](../../exercises/solutions/practice_ch05.py). Check all 17 positions of the large term against the `--ones 16` trace.

```bash
python3 -m pytest -q exercises/test_practice_ch05.py::test_practice_ch05_p6_order_sweep
```

[Chapter 5](../../chapters/ch05.md)
