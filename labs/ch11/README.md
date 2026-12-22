# 11 · Online softmax

Query 129 can see keys 0–129. Key 130 has score 32 and value 9, but it lies in the future. A correct causal head returns about **0.499** for the input below. If the answer is almost 9, check the mask before softmax.

## Python

Here is the whole calculation for feature 0 on the CPU. The query is 8 and the score scale is 1/8. Run the example from the repository root with [NumPy](../README.md#python).

```python
import numpy as np
from labs.ch11 import trace

q, k, v = trace.probe()
scores = (q @ k.T) / 8
scores[:, 130:] = -np.inf
lse = np.logaddexp.reduce(scores[0])
out = np.exp(scores - lse) @ v
print(round(out.item(), 6), round(lse, 6))
```

Look for `0.498941` and `5.185182`. The [CPU trace](trace.py), [single-stage Blackwell forward](fa4_simple.py) and [upstream driver](fa4.py) use the same marked keys. Compare the three outputs to see the effect of rounding.

### Four visible keys in plain Python

Take scores `[1, 3, 2, 5]` and values `[2, -1, 4, 0.5]`. These are the four terms that matter to six decimal places. Can [lab.py](lab.py) get 0.498941 with space for only two scores at once? These commands use only the standard library.

```bash
python3 labs/ch11/lab.py
python3 labs/ch11/lab.py --tile 4
python3 labs/ch11/lab.py --tile 1
```

After the first two scores, the sum of weights is 1.135335 and the sum of weighted values is −0.729329. The maximum rises from 3 to 5. Multiply both saved sums by `exp(3 - 5) ≈ 0.135335`, then add the last two contributions. The sums are now 1.203438 and 0.600444. Dividing gives 0.498941 for all three tile sizes. Skipping the correction gives −0.013812 with two keys per tile. Why does it pass the four-key test? With one tile of four, there are no earlier weights to rescale.

### Follow query 129 on the CPU

In [trace.py](trace.py), `probe` places scores 1 and 3 at keys 128 and 129, then 2 and 5 at keys 0 and 1. Key 130 would score 32. Find where `tiles` masks it and where `forward` selects the reference used for **both** sums. The FP64 trace models the arithmetic. It omits the other features and stops at the first masked key.

The first tile has scores 1 and 3 after masking. The second has a peak of 5. Can the old sums keep 3 as their reference and still return the right output? Use [the exercise environment](../README.md#python) with NumPy and pytest. No CUDA, PyTorch or FlashAttention installation is needed.

```bash
python3 labs/ch11/trace.py
python3 labs/ch11/trace.py --score 9
python3 labs/ch11/trace.py --score 9 --width 256
python3 -m pytest -q exercises/test_fa4_path.py
```

| CPU run | What to check |
|---|---|
| Default | Threshold 0 moves the reference to 5. Threshold 8 keeps 3. Both return `O[0]=0.498941` and `LSE=5.185182`. |
| `--score 9` | The gap exceeds eight in base two. Both rules print `ref=9 alpha=0.002479` on the second tile. |
| `--score 9 --width 256` | One tile covers the whole example. There are no old sums to correct. |

Key 128 has probability `exp(1 - 5.185182) ≈ 0.015219`. With a unit output gradient this is its value gradient. Its key gradient is `0.015219 * (2 - 0.498941) ≈ 0.022845`. For the default run, `backward` adds −0.060357 and 0.036760 to the query gradient. Its full-precision sum rounds to −0.023596. The key and value gradients for key 130 are zero. The [CPU tests](../../exercises/test_fa4_path.py) also compare gradients with finite differences on inputs with different query and value widths.

## CuTe Python

### Start with the short causal forward pass

Read [fa4_simple.py](fa4_simple.py) with the [kernel chapter](https://ita9naiwa.github.io/gpu-bible/kernels/fa4.html#kf-simple). This forward pass runs on data-center Blackwell (SM100 or SM103). It uses both Tensor Core products, TMEM for scores, weights and the running numerator, and TMA for the three input tiles. The single-stage schedule makes every handoff visible. No FlashAttention installation is required. Use the [CuTe environment](../README.md#gpu-setup) with DSL 4.9.0. The code uses its NVVM bindings for the `tcgen05` ordering fences.

```bash
python3 labs/ch11/fa4_simple.py
python3 labs/ch11/fa4_simple.py --dump
grep 'tcgen05.mma' fa4-dump/*.ptx
nvdisasm fa4-dump/*.cubin | grep -E 'UTCHMMA|LDTM|STTM|UTMALDG'
```

The fixed driver uses one head with 131 tokens and 64 features, contiguous FP16 inputs and FP32 outputs. The caller passes `v.T` as a view. Starting with query 129, follow the four 16-feature steps of $QK^T$ into TMEM. Why do the weights take only 64 columns for 128 keys? Find the two views of `base + 128`. The second product reads the packed FP16 numbers back in eight 16-key steps. The B300 cubin has four `UTCHMMA` instructions with two descriptor operands and eight with a TMEM left operand in the loop body.

The score-5 probe returns `0.499056` with LSE `5.185183` on B300. At score 9 the reference jumps from 3 to 9 and the output becomes `0.499976`. [Reproduce the rounding in NumPy](https://ita9naiwa.github.io/gpu-bible/kernels/fa4.html#kf-simple-check). The denominator receives the original FP32 weights. The second product sees their FP16 versions. The driver checks both probes and a random input against dense FP64. Use [the upstream driver](#run-flashattention-4-on-b300) for the pipelined forward and backward.

**Implementation notes.** This exercise extends [the book’s TMEM GEMM](../ch09/cute.py) to two products with a single live query tile. For the underlying APIs and operand layouts see NVIDIA’s [CuTe DSL GEMM](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_1.py) and [FMHA](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/examples/python/CuTeDSL/cute/blackwell/kernel/attention/fmha/fmha.py#L993-L1028) ([BSD-3-Clause](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/LICENSE.txt)). The reverse traversal, threshold and TMEM operand for PV follow the [FA4 forward implementation](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py) and [row update](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/softmax.py#L378-L396) ([BSD-3-Clause](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/LICENSE)). Here S, P and U have separate TMEM ranges, all warps participate in softmax, and a block waits for each product before moving on.

### A separate non-causal CuTe forward kernel

This teaching kernel runs a single non-causal FP16 head of width 64. Thread 1 in block 2 computes query 129 by walking the key tiles from left to right. The inputs here are random. At length 1,000 the last key tile has eight real keys and 24 padding slots. Can those slots change the sum of weights?

On a B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch11/cute.py
```

Find the two updates that use `alpha` in `flash_fwd_cute`. Change `BN=32` to `BN=16` in the call to `compile_for` in `main`. The last tile at `N=1000` still has eight real keys. Check that the attention output and logsumexp both pass their error bounds.

The test `start + j < N` excludes padding from both sums. The causal probe also excludes future keys inside a tile, even when the keys are real.

### Run FlashAttention-4 on B300

In [fa4.py](fa4.py), `out, lse = forward(q, k, v, causal, scale)` calls `flash_attn_func`. The inputs have shape `(batch, token, head, feature)`. The log sums have shape `(batch, head, token)`. The next line asks PyTorch for `dq, dk, dv`. Does the large future score disappear from the forward result **and** both gradients at key 130?

Start with the [GPU setup](../README.md#gpu-setup) on Linux. The recorded run used PyTorch `2.11.0+cu130` and CUDA 13.0. Add the CuTe package in that Python environment.

```bash
python3 -m pip install 'nvidia-cutlass-dsl[cu13]==4.9.0' 'flash-attn-4==4.0.0b44'
```

Does the probe recover the CPU value of 0.498941 after rounding to BF16? Run the probe and dense checks before interpreting the optional timing. The dense check makes the one real key in the last tile visible to every query.

```bash
python3 labs/ch11/fa4.py --probe
python3 labs/ch11/fa4.py --dense --seqlen 513
python3 labs/ch11/fa4.py --bench
```

The driver prints the imported `flash_attn.cute.interface` path, package versions and device. The chapter follows the [source revision listed for the package](https://github.com/Dao-AILab/flash-attention/tree/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute). Use the printed path to inspect a local run.

1. **Probe the mask.** `set_probe` embeds the CPU example in BF16 tensors of shape `(1, 1024, 4, 128)`. Only `dout[0, 129, 0, 0]` is nonzero. The recorded B300 output was 0.498046875 with log sum 5.185182571. Both gradients at key 130 printed zero.
2. **Check a partial tile.** The dense test has 513 tokens, one past a multiple of 128. Run again at 512 to isolate the effect of the last token. Both use random inputs and the usual scale `1 / sqrt(128)`.
3. **Check before timing.** `reference` explicitly forms the scores in FP32 and uses PyTorch autograd. `check` compares the output, log sums and all three input gradients. The driver caps length at 4,096 because the reference consumes memory proportional to the square of the length.
4. **Read the timing boundary.** The default benchmark uses random causal inputs and 1,024 tokens. After warm-up the recorded CUDA event medians were 61.98 µs per forward call and 485.50 µs per backward call. Each median covers eleven intervals of twenty calls each. The backward loop reuses one saved forward graph. These measurements cover the calls on that stream, including any gaps between kernels.

To follow the CuTe implementation, start at [the interface](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L4074-L4100). Find [the two forward MMAs](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L675-L731) and [the five backward MMAs](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L3205-L3309). Write down which axis each product sums over. Which gradients need contributions from more than one query?

## Exercises

For Problem 2, implement `streaming_attention`. Compare each partial row with a full softmax over the keys seen so far. For the two tiles above, the first partial row gives about −0.642391 and the full row gives 0.498941.

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex11_streaming_matches_naive
```

[Problems](../../exercises/problems/ex11_online_softmax.md) · [Solution](../../exercises/solutions/ex11_online_softmax.py) · [Chapter 11](../../chapters/ch11.md)
