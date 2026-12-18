# 10 · Fused residual add and RMSNorm

If a five-column row fits in eight slots, which zeros count toward its mean square?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch10/lab.py
python3 labs/ch10/lab.py --width 8
python3 labs/ch10/lab.py --last 5
```

The first two tiles look identical. Both contain 3 and 4 followed by six zeros. At width five, the mean square is `25 / 5`, so the first output is 1.342. At width eight, all six zeros count and the output rises to 1.697. Predict the new numerator when the fifth column holds 5.

## CuTe Python

On a B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch10/cute.py
```

Find `_fused_add_rmsnorm_1pass_kernel`. For `D = 5000`, two full tiles consume 4096 columns. Check that the last tile admits 904 columns and that the reduction still divides by 5000. Look for the `[PASS] tail shape` line comparing both outputs with the FP64 reference.

## Exercises

In Problem 1, extend the transfer count to 8192 rows. Count the shared weight vector once for the matrix. Implement `chain_elems` and `chain_bytes`.

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex10_rmsnorm_bytes
```

[Problems](../../exercises/problems/ex10_fusion_traffic.md) · [Solution](../../exercises/solutions/ex10_fusion_traffic.py) · [Chapter 10](../../chapters/ch10.md)
