# 10 · Tile padding and rotary embedding

## Python

### Which zeros count in a padded tile?

Put 3 and 4 in the first two columns and fill the rest with zeros. The sum of squares stays at 25. How does [lab.py](lab.py) handle five real values in an eight-position tile? It reports Python results before the final BF16 cast.

```bash
python3 labs/ch10/lab.py
python3 labs/ch10/lab.py --width 8
python3 labs/ch10/lab.py --last 5
```

The first two tiles look identical. Both contain 3 and 4 followed by six zeros. At width five, the mean square is `25 / 5`, so the first output is 1.342. At width eight, all six zeros count and the output rises to 1.697. When the fifth column holds 5, the numerator rises to 50. At width five that gives 0.949. The transfer model for this lab starts with four kernels, so look for 47 transfers versus 25. It leaves out the saved row scale.

### Check the gradients with NumPy

Does the residual path affect both input gradients? [model.py](model.py) differentiates a loss that uses both `h` and `y`, then perturbs each input in turn.

```bash
python3 labs/ch10/model.py
```

Find the checks for `dx`, `dr` and `dw` on seven rows of width 33. Each maximum absolute discrepancy should be below `1e-6`. The traffic table above them estimates transfer times under assumed bandwidths.

## CuTe Python

In a head of width 128, which feature pairs with column 7? [cute.py](cute.py) pairs the first half with the second, so column 7 needs column 71. Each thread reads both values, applies the sine and cosine coefficients and writes its result once.

```bash
python3 labs/ch10/cute.py
```

With the [GPU setup](../README.md#gpu-setup), the program checks the result against an FP64 calculation. Find `partner` in the kernel. Which column does it select for column 135 in the next head?

## Exercises

In Problem 1, extend the transfer count to 8192 rows. Count the shared weight vector once for the matrix. Implement `chain_elems` and `chain_bytes`.

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex10_rmsnorm_bytes
```

[Problems](../../exercises/problems/ex10_fusion_traffic.md) · [Solution](../../exercises/solutions/ex10_fusion_traffic.py) · [Chapter 10](../../chapters/ch10.md)
