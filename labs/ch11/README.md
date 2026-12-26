# 11 · Online softmax

## Python

Take scores `[1, 3, 2, 5]` and values `[2, -1, 4, 0.5]`. Can [lab.py](lab.py) get 0.498941 with space for only two scores at once? These commands use only the standard library.

```bash
python3 labs/ch11/lab.py
python3 labs/ch11/lab.py --tile 4
python3 labs/ch11/lab.py --tile 1
```

After the first two scores, the sum of weights is 1.135335 and the sum of weighted values is −0.729329. The maximum rises from 3 to 5. Multiply both saved sums by `exp(3 - 5) ≈ 0.135335`, then add the last two contributions. The sums are now 1.203438 and 0.600444. Dividing gives 0.498941 for all three tile sizes. Skipping the correction gives −0.013812 with two keys per tile. Why does it pass the four-key test? With one tile of four, there are no earlier weights to rescale.

## CuTe Python

This teaching kernel runs a single non-causal FP16 head of width 64. Thread 1 in block 2 computes query 129 by walking the key tiles from left to right. The inputs here are random. At length 1,000 the last key tile has eight real keys and 24 padding slots. Can those slots change the sum of weights?

On a B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch11/cute.py
```

Find the two updates that use `alpha` in `flash_fwd_cute`. Change `BN=32` to `BN=16` in the call to `compile_for` in `main`. The last tile at `N=1000` still has eight real keys. Check that the attention output and logsumexp both pass their error bounds.

The test `start + j < N` excludes padding from both sums.

## Exercises

For Problem 2, implement `streaming_attention`. Compare each partial row with a full softmax over the keys seen so far. For the two tiles above, the first partial row gives about −0.642391 and the full row gives 0.498941.

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex11_streaming_matches_naive
```

[Problems](../../exercises/problems/ex11_online_softmax.md) · [Solution](../../exercises/solutions/ex11_online_softmax.py) · [Chapter 11](../../chapters/ch11.md)
