# Modern GPU Programming · Three kernels

## Two tokens through one attention head

Change only the second token. Which output is allowed to change? From the folder containing `labs/`, run this with plain Python.

```bash
python3 labs/ch01/one_head.py
```

```text
last = +5    output = [3.13049, 2.68328]
last = -5    output = [3.13049, 0.44721]
```

In `causal_attention`, the slices `k[:i + 1]` and `v[:i + 1]` hide the second token from the first. The first output stays at 3.13049. Now open the first line of `one_head` and change a number *within* a token.

## 1. Change the last input

A model normalizes a row of five values with all weights set to 1. Each output divides its input by the same number,
`sqrt(sum(x*x for x in row) / 5 + 1e-6)`. If you leave the first input alone and change the last one, does the first output move?

Check with plain Python from the folder containing `labs/` and `exercises/`.

```bash
python3 labs/ch01/one_row.py
```

```text
[3, 0, 0, 0, 0]  ->  y[0] = 2.23607
[3, 0, 0, 0, 4]  ->  y[0] = 1.34164
```

The first value stays at 3. Adding the 4 raises the mean square from 1.8 to 5, so the scale shrinks. To test your prediction, change the 4 to −4 in `one_row.py`. Its square is still 16, so the first output stays at `1.34164`.

## 2. Follow the same value through a kernel

The first result above was `1.34164`. A GPU check prints `1.34375`. Did the warp lose a contribution? Start with one thread and keep the row fixed.

```bash
python3 labs/ch10/trace.py --stage naive
```

```text
Input: [3, 0, 0, 0, 4]  (all weights = 1)
Sum of squares = 25
Mean square    = 25 / 5 = 5
Scale          = 1 / sqrt(5 + 1e-06) = 0.44721355
y[0] = 3 * scale = 1.34164065  (BF16: 1.34375)
```

Read the trace from the bottom up. The two outputs first differ when a value is stored. Near 1, consecutive BF16 numbers are 1/128 apart. Multiplying `1.34164065` by 128 gives about 171.73. The nearest integer is 172, so the stored value is `172/128 = 1.34375`. If the square of the 4 had disappeared, the **second line** would already say 9. Changing the output type could never fix that.

Now make the 4 cross a boundary. A block of 256 threads with eight values each can cover 2,048 columns in one trip. Width 2,051 leaves three more columns. After that, try the same idea on a dot product. Only `k=3` and `k=67` contribute to row 17, column 2. Expect $6 × 5 + 2 × 7 = 44$ even when the two products land in separate tiles.

| Question | Run on the CPU | What to check |
|---|---|---|
| What if warp 0 cannot see the 4? | `python3 labs/ch10/trace.py --stage block --width 33` | The first two warp totals must be 9 and 16. |
| Who reads the last value of a wider row? | `python3 labs/ch10/trace.py --stage vector --width 2051` | Thread 0 reads three valid values in its last pack. |
| Does the dot product keep its first contribution? | `python3 labs/ch07/trace.py --k 128` | Look for `C[17,2] = 30 + 14`. Resetting at the second tile leaves only 14. |

## 3. Compare two attention scores

Query 129 may use keys 0 through 129. A future key, 130, has a score of 32. Can it change the weighted average or receive any gradient from this query? Raise the score of **key 1** from 5 to 9 and watch both keys.

For the attention example and CPU tests, use Python 3.10 or later with NumPy and pytest.

```bash
python3 -m pip install 'numpy>=2,<3' pytest
python3 labs/ch11/trace.py
python3 labs/ch11/trace.py --score 9
```

Query 129 gives `O[0]=0.498941` in the first run. The second run gives `0.499977`. At threshold 8 the reference now jumps from 3 to 9. The weight of key 1 rises from `0.830953` to `0.996288` (read `dV` for this unit output gradient). Both runs exclude key 130 before normalization, so its `dK` and `dV` stay zero.

Run the checks for all three kernels with one command.

```bash
python3 -m pytest -q exercises/test_rmsnorm_path.py exercises/test_gemm_path.py exercises/test_fa4_path.py
```

## Compare the CuTe implementations on B300

Can the GPU preserve the 44 and the two zeros? The probe checks those entries alongside the full reference comparisons. Keep each GPU driver beside its own `cute.py`. Use a Linux environment with CUDA 13, its toolkit and Python bindings, and a CUDA-enabled PyTorch build. The book used PyTorch 2.11.0+cu130. The two `fa4.py` checks and the optional attention benchmark call the upstream FlashAttention-4 package. Start with `fa4_simple.py` to read a complete causal forward pass without installing FlashAttention. It visits the last tile first and uses TMA, Tensor Cores and TMEM on SM100 or SM103. The separate `cute.py` kernel in that directory is noncausal.

```bash
python3 -m pip install 'nvidia-cutlass-dsl[cu13]==4.9.0' apache-tvm-ffi
python3 labs/ch10/rmsnorm.py --stage naive --shape 7 5 --check-only
python3 labs/ch10/rmsnorm.py
python3 labs/ch07/gemm.py --probe
python3 labs/ch11/fa4_simple.py
```

On B300 expect `0.499056` at score 5 and `0.499976` at score 9. The difference from the CPU trace comes from packing the weights into FP16 before the second Tensor Core product. Run `python3 labs/ch11/fa4_simple.py --dump` to inspect both multiplies in the generated PTX and cubin under `fa4-dump/`. Both probes compare the entire output and each row’s log sum against FP64. Next compare the optimized implementation and its gradients.

```bash
python3 -m pip install 'flash-attn-4==4.0.0b44'
python3 labs/ch11/fa4.py --probe
python3 labs/ch11/fa4.py --dense --seqlen 513
```

Once the checks pass, how do the implementations compare on larger inputs? These optional runs include timing.

```bash
python3 labs/ch07/gemm.py --size 2048 --bench
python3 labs/ch11/fa4.py --bench
```

Check all the outputs before comparing times. Use the same shapes, data types and timing boundaries as the book. A single shape or a single GPU cannot tell you which implementation will win on another workload.
