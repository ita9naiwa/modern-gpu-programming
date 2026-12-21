# 10 · Fused residual add and RMSNorm

Add `[1, 0, 0, 0, 4]` and `[2, 0, 0, 0, 0]`. The next decoder layer needs the sum `h = [3, 0, 0, 0, 4]` and a normalized copy `y`. With unit weights the five squares sum to 25, the scale is `1 / sqrt(5 + 1e-6)` and `y[0]` rounds to **1.34375** in BF16. Changing the last entry changes that first result, as in [the two rows in Chapter 1](../ch01/#change-one-number).

The last two kernels compute both outputs. One writes `h` and reads it back. The other saves a copy per thread. Run the examples from the repository root.

## Python

### Follow one row on the CPU

Do the two ways of handling `h` agree? Try the complete CPU models in [trace.py](trace.py).

```python
from labs.ch10.trace import fused_bf16, split_bf16

x, r = [1, 0, 0, 0, 4], [2, 0, 0, 0, 0]
w = [1] * 5
h, scale, y = fused_bf16(x, r, w)
assert (h, scale, y) == split_bf16(x, r, w)
assert y == [1.34375, 0, 0, 0, 1.7890625]
```

The CPU helpers return `h, scale, y`. The GPU operator in [cute.py](cute.py) returns `y, h, rstd`, where `rstd` contains one scale per row. The training wrapper returns only `y, h` and saves the scale for backward.

To isolate the normalization, give the first four kernels the sum as their input. Where does the first result change from `1.34164` to `1.34375`? The last line shows the value before and after rounding to BF16.

```bash
python3 labs/ch10/trace.py --stage naive
```

Who owns the last column at width 33? Does that change at width 2,051? The last two commands then switch inputs to test residual rounding. They add `1 + 1/256` in column 0 and put a 1 in the last column.

```bash
python3 labs/ch10/trace.py --width 33
python3 labs/ch10/trace.py --stage vector --width 2051
python3 labs/ch10/trace.py --stage split
python3 labs/ch10/trace.py --stage fused
```

[trace.py](trace.py) uses Python arithmetic to show who owns a value and where rounding matters. The GPU kernels accumulate in FP32. Compare the ownership and outputs, allowing for differences in the order and precision of the additions.

| Read | Function in the GPU lab | What to trace |
|---|---|---|
| [1 · One thread](../../chapters/ch01.md#rmsnorm-from-one-row-to-one-gpu-thread-rmsnorm-start-unnumbered) | `naive` | The 3 is read twice. Its output rounds to 1.34375 in BF16. |
| [2 · One warp](../../chapters/ch02.md#one-warp-per-rmsnorm-row-rmsnorm-layout-unnumbered) | `warp` | At width 33, lane 0 owns both 0 and 32. Move the 4 with `--other 31`. |
| [3 · A block](../../chapters/ch03.md#rmsnorm-across-eight-warps-rmsnorm-reduce-unnumbered) | `block` and `block_scale` | Threads 0 and 32 now write 9 and 16 to different shared slots. |
| [3 · Eight values](../../chapters/ch03.md#saving-eight-bf16-values-at-a-time-rmsnorm-vector-unnumbered) | `vector` | At width 2,051, thread 0 reads three values from tile 1. Five positions need a guard. |
| [4 · Machine code](../../chapters/ch04.md#did-the-rmsnorm-loads-stay-128-bits-wide-rmsnorm-sass-unnumbered) | `prepare` and `launch` | For two full tiles, find four wide loads and two wide stores. |
| [5 · Timing](../../chapters/ch05.md#check-and-time-four-rmsnorm-kernels-rmsnorm-measure-unnumbered) | `experiment` and `reference` | Check the scale, output and untouched padding before timing. |
| [10 · Residual addition](../../chapters/ch10.md#can-we-skip-one-read-of-the-residual-sum-rmsnorm-fused-unnumbered) | `prepare` in [rmsnorm.py](rmsnorm.py) and `_fused_add_rmsnorm_1pass_kernel` in [cute.py](cute.py) | In the two CPU rounding probes, storing 1 but normalizing 1 + 1/256 changes the first output from 1.578125 to 1.5859375. |

For a harder test, put 3 at column 257 and 4 at column 32, then move the 4 to column 2,305. Which mappings would let one warp see both? Try [the Chapter 13 audit](../ch13/).

### Which zeros count in a padded tile?

Move the 4 to column 1. The sum of squares stays at 25. How does [lab.py](lab.py) handle five real values in an eight-position tile? It reports Python results before the final BF16 cast.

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

### Check and time the six GPU stages

Do all six kernels preserve both the last valid column and the padding beyond it? For the optional B300 run, follow the [GPU setup](../README.md#gpu-setup) and keep [rmsnorm.py](rmsnorm.py) and [cute.py](cute.py) together. Select a single stage or omit `--stage` to run all six. The default checks four seven-row cases and times only the 4,096 by 4,096 case. An explicit `--shape M D` times that case unless you include `--check-only`. The lab limits `D` to 8,192.

```bash
python3 labs/ch10/rmsnorm.py --stage naive --shape 7 5 --check-only
python3 labs/ch10/rmsnorm.py --shape 7 2051 --check-only
python3 labs/ch10/rmsnorm.py
```

At width five, look for `pitch=8` and `y[0,0]=1.34375`. At width 2,051, expect `pitch=2056` and `y[0,0]=27.125`. The first four stages read `x` and return `y` and the scale. Compare `split` only with `fused`. Both add `r`, return the BF16 sum `h` and normalize that rounded sum. The default GPU probes put 3 and 4 in the first row and zeros in the second, then test random rows. The CPU rounding probes deliberately use a different input.

CuTe DSL 4.9.0 emitted a deprecation warning for `cutlass.utils.SmemAllocator` in both files. The following measurements used that version and the code shown here.

For reference, a single B300 SXM6 PC run with PyTorch 2.11.0+cu130 and CuTe DSL 4.9.0 measured these medians at `M = D = 4096`. CUDA events bracketed five calls in each of seven trials after three warm-ups. Buffers were reused.

| Operation | Median time per call (µs) |
|---|---|
| Plain RMSNorm | `naive` 2,536.448 · `warp` 36.909 · `block` 22.944 · `vector` 12.506 |
| Residual add and RMSNorm | `split` 30.586 · `fused` 28.870 |

For a separate disassembly run, use `--stage vector --shape 4096 4096 --check-only --dump-dir .local/rms`. CuTe DSL 4.9.0 rejected `nvdisasm` 13.3 for its automatic SASS dump. [Chapter 4](../../chapters/ch04.md#did-the-rmsnorm-loads-stay-128-bits-wide-rmsnorm-sass-unnumbered) explains how to keep the cubin and inspect it separately. The chapter’s excerpts came from a manual disassembly with `nvdisasm` 13.5.37.

### Wider rows and training in CuTe Python

Which threads handle the last column in the single-pass and two-pass kernels? On a B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch10/cute.py
```

Find `_fused_add_rmsnorm_1pass_kernel`. For `D = 5000`, two full tiles consume 4096 columns. Check that the last tile admits 904 columns and that the reduction still divides by 5000. Look for the `[PASS] tail shape` line comparing both outputs with the FP64 reference.

In the single-pass test, thread 112 handles column `4096 + 112 * 8 + 7 = 4999`. In the `[PASS] 2-pass tail` test, thread 135 handles it at `19 * 256 + 135`. These runs keep the reference sum in FP64 and compare absolute errors. The six-stage driver rounds the reference sum to BF16 before normalization and checks `h` exactly.

This script also checks a compiled forward call, separate backward gradients and CUDA Graph replay. Read the `dx`, `dr` and `dw` relative errors independently. The compiled forward test alone cannot check the backward rule.

## Exercises

Check the ownership maps, the scale of an all-zero row, the BF16 tie and the last pack of a partial tile.

```bash
python3 -m pytest -q exercises/test_rmsnorm_path.py
```

In Problem 1, extend the transfer count to 8192 rows. Count the shared weight vector once for the matrix. Implement `chain_elems` and `chain_bytes`.

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex10_rmsnorm_bytes
```

[Problems](../../exercises/problems/ex10_fusion_traffic.md) · [Solution](../../exercises/solutions/ex10_fusion_traffic.py) · [Chapter 10](../../chapters/ch10.md)

Next, [reuse inputs in a matrix multiplication](../../chapters/ch06.md#from-a-normalized-row-to-a-matrix-product-gemm-start-unnumbered).
