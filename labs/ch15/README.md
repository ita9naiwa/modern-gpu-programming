# 15 · MoE routing and expert padding

Token 3 gets 4 from expert 1 and 12 from expert 4. Expect `0.75 × 4 + 0.25 × 12 = 6` before adding the residual and shared branch. If you see 3, which result was dropped?

Eight assignments fit into twelve slots. Which two slots hold token 3?

## Python

Run [lab.py](lab.py) from the repository root. Predict the second slot before changing the tile size.

```bash
python3 labs/ch15/lab.py
python3 labs/ch15/lab.py --tile 1
python3 labs/ch15/lab.py --tile 2
```

With four rows per tile, expert 4 starts at slot 8. Its third assignment lands at slot 10. At tile sizes 1 and 2 that second destination moves to 7 and 8 respectively. Reading only slots 0–7 in the four-row case recovers the contribution from slot 2 and drops the other half of the sum. Skipping the padding sentinel keeps both contributions, `0.75 × 4 + 0.25 × 12 = 6`, at every tile size.

## CuTe Python

Can the GPU recover the same offsets and leave unused slots alone? After [GPU setup](../README.md#gpu-setup) on a B300, find `align_small_fused_kernel` in [cute.py](cute.py).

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

For counts `[310, 0, 45, 128, 19, 512, 3, 7]`, the occupied tiles shrink from 1,536 to 1,072 slots. That saves 464 rows and keeps all 1,024 assignments.
