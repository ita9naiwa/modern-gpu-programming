# 11 · Online softmax

If the highest score appears in the last tile, what happens to the weights from the first tile?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch11/lab.py
python3 labs/ch11/lab.py --tile 4
python3 labs/ch11/lab.py --tile 1
```

In the default run, the maximum rises from 3 to 5. Multiply both saved sums by `exp(3 - 5) ≈ 0.135335` before adding the next tile. The output stays at 0.498941 for all three tile sizes. Explain why skipping this multiplication passes the four-key tile test.

## CuTe Python

On a B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch11/cute.py
```

Find the two updates that use `alpha` in `flash_fwd_cute`. Change `BN=32` to `BN=16` in the call to `compile_for` in `main`. The last tile at `N=1000` still has eight real keys. Check that the attention output and logsumexp both pass their error bounds.

## Exercises

For Problem 2, implement `streaming_attention`. Compare each partial row with a full softmax over the keys seen so far.

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex11_streaming_matches_naive
```

[Problems](../../exercises/problems/ex11_online_softmax.md) · [Solution](../../exercises/solutions/ex11_online_softmax.py) · [Chapter 11](../../chapters/ch11.md)
