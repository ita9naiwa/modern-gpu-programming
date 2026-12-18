# 15 · MoE routing and expert padding

Eight assignments fit into twelve slots. Which two slots hold token 3?

## Python

Run [lab.py](lab.py) from the repository root. Predict the second slot before changing the tile size.

```bash
python3 labs/ch15/lab.py
python3 labs/ch15/lab.py --tile 1
python3 labs/ch15/lab.py --tile 2
```

With four rows per tile, expert 4 starts at slot 8. Its third assignment lands at slot 10. Reading only slots 0–7 recovers the contribution from slot 2 and drops the other half of the sum. Skipping the padding sentinel keeps both contributions, `0.75 × 4 + 0.25 × 12 = 6`, at every tile size.

## CuTe Python

After [GPU setup](../README.md#gpu-setup) on a B300, find `align_small_fused_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch15/cute.py
```

In the alignment sweep, add `4` to the `tile_M` choices and rerun. Compare the padded offsets with `ref_align_cpu`. Empty experts take zero rows, and every unused entry of `sorted_ids` still holds the sentinel `R`.

## Exercises

[Chapter 15](../../chapters/ch15.md) · [Problems](../../exercises/problems/ex15_moe_nvfp4_grouped_gemm.md) · [Solution](../../exercises/solutions/ex15_moe_nvfp4_grouped_gemm.py)

For problem 4, implement `moe_padding_bounds`. How many padded rows do you save by reducing the tile size from 128 to 16?

```bash
python3 -m pytest -q exercises/test_practice_ch15.py::test_ex15_moe_padding_bounds
```
