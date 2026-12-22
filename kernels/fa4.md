# FlashAttention-4 {#kernel-fa4}

::: chapterlead
Open [the two calls in the FA4 driver](#src-fa4-L145). The forward pass must ignore a future token. The backward pass must keep its gradient from leaking through the same mask. Follow one output through the CuTe kernels on Blackwell, then explain how saving it in BF16 can nearly double a different token’s gradient.
:::

## What does the FA4 call compute for token 129? {#kf-row}

At training time the model can process a whole sentence in parallel. Token 129 has access to its own features and those of tokens 0 through 128. Reading token 130 would let it cheat. A **causal mask** excludes future positions inside attention. To find any leak, give position 130 an enormous score and a distinctive value, 9. All positions here start at zero, and the query and key sequences have equal length.

Here is the call we will take apart. The [two-token head](#one-head) shows where the inputs come from. A [matrix projection](#kernel-matmul) of each token supplies a query $Q_i$ for asking which tokens matter, a key $K_i$ for matching that query and a value $V_i$ for contributing to the answer. The call operates on several such heads independently.

``` {.python title="The two calls in labs/ch11/fa4.py"}
out, lse = forward(q, k, v, causal, scale)
dq, dk, dv = backward(out, q, k, v, dout)
```

Start in [`main`](#src-fa4-L114) in `labs/ch11/fa4.py`. The `--probe` switch calls [`set_probe`](#src-fa4-L14) to replace random data with a case we can solve by hand. The driver enables gradients for `q`, `k` and `v`. Its [two wrappers](#src-fa4-L49) call `flash_attn_func` and then PyTorch autograd. In the first wrapper, `num_splits=1` lets one owner finish each query without a [merge across groups of keys](#ch09:split-kv). `return_lse=True` exposes one saved number per query. We will need it when the scores are gone.

::: {.lab-source file="labs/ch11/fa4.py" lines="49-65" title="Call the upstream CuTe forward path and request the three input gradients"}
:::

Use the files in this order. If you want to follow the code straight through, the section links take you to the same values in the implementation.

| Start here | Follow this value |
|:---|:---|
| [`fa4.py`](#src-fa4-L14) | The three indices 128, 129 and 130 in the probe become three neighboring scores. |
| [`interface.py` and `config.py`](#kf-launch) | The shape and `causal=True` select a tile layout and a compiled function. |
| [`flash_fwd_sm100.py`](#kf-warp) and [`softmax.py`](#kf-threshold) | A raw dot product becomes a weight. A correction may have to reach the old output before the next multiply. |
| [`flash_bwd_preprocess.py`](#kf-preprocess) and [`flash_bwd_sm100.py`](#kf-pair) | The saved output and log sum suffice, together with the inputs and upstream gradient, to reconstruct the three derivatives. |
| [`fa4.py` again](#kf-checks) | Compare those values with a full PyTorch calculation on the same inputs. |

The GPU test uses tensors with shape `(1, 1024, 4, 128)`. That gives us one sequence of 1,024 tokens, four heads and 128 features per head. We want to explain `out[0, 129, 0, 0]`. The CPU reference gives **0.498941**. A recorded B300 run gives **0.498046875**. They look close. One of the gradients in those same runs differs by almost a factor of two. We will use the forward calculation to explain why.

**Why 129?** The implementation we will read takes keys in groups of 128. Query 127 sees one complete group. Query 128 also sees the first key of a second group. One query later we have two visible keys in that group, enough to compute a weighted average by hand. Put the trap at 130. A kernel that skips whole future groups must still exclude this one key *within* a group it needs.

```text
Key index     0    1       2 ... 127  | 128  129   130 ... 255 | 256 ...
Query 127     yes  yes     yes        |  ·    ·     ·           |  ·
Query 128     yes  yes     yes        | yes   ·     ·           |  ·
Query 129     yes  yes     yes        | yes  yes    ·           |  ·
                                       └─ first tile visited ──┘
```

**How can we check a 128-feature dot product by hand?** Set only feature 0 of the query to 8. Set the other 127 features to zero. A score is $s_j=c\,Q_{129}\cdot K_j$. A typical choice of scale is $c=1/\sqrt{128}$, about 0.0884. For this test we deliberately pass $c=1/8$. Now each score equals the number we put in feature 0 of that key. We can drop the zero features on the CPU and keep the same scale. We also drop keys after 130, all of which are outside the visible prefix.

The first [matrix multiplication](#gemm-start) takes a dot product over **features**. For one query, transposing the key matrix turns its 131 rows into 131 columns. The result contains one score per key. The examples run on a CPU. Install NumPy once with `python3 -m pip install numpy` if needed.

``` {.python numpy="kf_causal_row" title="Build one query with a tempting future key"}
import numpy as np

q = np.array([[8.]])
k = np.full((131, 1), -64.)
v = np.zeros_like(k)
keys = [0, 1, 128, 129, 130]
k[keys, 0] = [2, 5, 1, 3, 32]
v[keys, 0] = [4, 0.5, 2, -1, 9]
scores = (q @ k.T) / 8
assert scores.shape == (1, 131)
np.testing.assert_array_equal(scores[0], k[:, 0])
```

Keys 2 through 127 are legitimate inputs. Giving them score −64 makes their combined contribution to the denominator tiny enough to ignore in a six-decimal hand calculation. The program keeps all 126. Key 130 has the opposite property. Its score is 27 above the largest visible score, so it would get $e^{27}$ times as much weight as that key if admitted.

::: {.lab-source file="labs/ch11/fa4.py" lines="14-28" title="Embed the five marked positions in the GPU inputs and select a single output to differentiate"}
:::

## Where must the mask act? {#kf-mask}

An attention head turns scores into fractions with [softmax](#ch09:safe-softmax-and-the-problem). Exponentiate each eligible score and divide by the sum of those exponentials. Subtracting the same number $m$ from every score scales numerator and denominator by $e^{-m}$, which cancels. Choosing the largest eligible score keeps the largest exponential at one.

Set a forbidden score to $-\infty$ before finding that maximum. Its exponential is zero. The second matrix product now sums over **keys**. Each output feature takes the same fractions of a different column of $V$.

``` {.python numpy="kf_causal_row"}
def attend(s, values):
    m = s.max()
    w = np.exp(s - m)
    p = w / w.sum()
    return (p @ values).item(), m + np.log(w.sum()), p

masked = scores.copy()
masked[:, 130:] = -np.inf
out, lse, p = attend(masked, v)
print(round(out, 6), round(lse, 6), p[0, keys].round(6))
assert round(out, 6) == 0.498941 and round(lse, 6) == 5.185182
assert p[0, 130] == 0
```

| Key | Score before masking | Probability | Value | Contribution to feature 0 |
|---:|---:|---:|---:|---:|
| 0 | 2 | 0.041371 | 4 | 0.165483 |
| 1 | 5 | 0.830953 | 0.5 | 0.415476 |
| 128 | 1 | 0.015219 | 2 | 0.030439 |
| 129 | 3 | 0.112457 | −1 | −0.112457 |
| 130 | 32 | 0 | 9 | 0 |

The full probability row sums to one before rounding. Adding the last column explains why our answer is so close to 0.5. Key 1 supplies most of the weight. The positive contributions of keys 0 and 128 compete with the negative contribution of key 129.

The other result, `lse`, is the **logsumexp** $L=\ln\sum_j e^{s_j}$. Our scaled weights sum to $\ell=\sum_j e^{s_j-m}$, so $L=m+\ln\ell$. Saving this one number will let us recover a particular fraction as $e^{s_j-L}$ during backward.

**Would zeroing the future value work?** Try it. For the last line, leave the future value untouched and remove the mask altogether.

``` {.python numpy="kf_causal_row"}
zero_future = v.copy()
zero_future[130] = 0
wrong, _, _ = attend(scores, zero_future)
leaked, _, _ = attend(scores, v)
print(f"Value zeroed {wrong:.3e}, unmasked {leaked:.6f}")
assert 0 < wrong < 2e-12
assert round(leaked, 6) == 9
```

The output collapses to roughly $1.13\times10^{-12}$ when we zero the value. The score of 32 still takes almost all the probability. Multiplying its share by zero leaves almost nothing for the visible values. A near-zero answer and an answer near 9 can point to the same missing score mask.

:::: {#kf-mask-test .checkpoint}
Change one visible score, then admit the future key

Raise key 1’s score from 5 to 9. Keep its value at 0.5. Which way should the output move? Now allow key 130 as well. Does raising the visible score protect the row against this leak?

::: solution
The answer moves closer to 0.5, from 0.498941 to 0.499977. The new score of 9 makes that value more persuasive. Admitting key 130 still brings the output to 9 at six decimals. Its score of 32 wins by 23 even against the improved key. Restore the mask and score 5 for the next calculation.
:::
::::

## How can we discard scores before the last key arrives? {#kf-online}

With 1,024 tokens and four heads, a full FP32 score tensor uses $4\times1024^2\times4=16$ MiB. Make the context eight times longer and it takes 1 GiB. A second full tensor of probabilities at the same precision would cost just as much. FlashAttention [keeps small tiles on chip](#ch09:memory-bound) and reuses the space. The problem is that the fraction we just computed for key 128 depends on a key we might not have read yet.

The [load loop](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2171-L2200) starts at the right edge of the allowed range. We see keys 128 and 129 first. Use 3 as the reference. The weights are $e^{-2}$ and 1. With values 2 and −1, the two sums worth keeping are

$$
\ell=e^{-2}+1=1.135335,\qquad U=2e^{-2}-1=-0.729329.
$$

If we stopped now, the answer would be about −0.642391. We have already used the value of key 128. Its old weight $e^{-2}$ can go away. Read the next tile, keys 0 through 127, and discover that the largest score is now 5. How do we turn the discarded weight into $e^{1-5}$?

Write the new weight as $e^{1-3}e^{3-5}$. Every previous term gets the **same multiplier** $\alpha=e^{3-5}$. We can apply it to the totals instead of revisiting the keys. The numerator $U$ is a vector in a real head, so each of its 128 components gets this correction. The denominator $\ell$ needs it once.

| Moment | Reference in use | Weight sum $\ell$ | Weighted sum $U_0$ |
|:---|---:|---:|---:|
| After keys 128 and 129 | 3 | 1.135335 | −0.729329 |
| Convert old sums to the new reference | 5 | 0.153651 | −0.098704 |
| Add contributions from keys 0–127 | 5 | 1.203438 | 0.600444 |

Divide once. The quotient returns to **0.498941**. This is [online softmax](#ch09:online-softmax). At every tile boundary, the two saved sums describe all eligible keys seen so far in the same units. The reference says which units. Check that statement after each trip with a small program. The four terms below keep the two tile boundaries from our hand calculation.

``` {.python numpy="kf_two_tiles" title="Catch the first wrong update, even if a later update hides it"}
import numpy as np

s = np.array([1., 3., 2., 5.])
v = np.array([2., -1., 4., 0.5])
m, ell, u = -np.inf, 0., 0.
tile_outputs = []
for start in (0, 2):
    stop = start + 2
    tile = slice(start, stop)
    new = max(m, s[tile].max())
    alpha = np.exp(m - new)
    w = np.exp(s[tile] - new)
    ell = alpha * ell + w.sum()
    u = alpha * u + w @ v[tile]
    m = new
    tile_outputs.append((w @ v[tile]) / w.sum())

    # Direct check over all keys visited up to this point.
    direct = np.exp(s[:stop])
    np.testing.assert_allclose(u / ell, direct @ v[:stop] / direct.sum())
    print(stop, round(ell, 6), round(u, 6), round(u / ell, 6))

assert round(u / ell, 6) == 0.498941
assert round(np.mean(tile_outputs), 6) == 0.0118
```

**Why can’t we average the two tile outputs?** They contain two keys each. But the first tile owns only $0.153651/1.203438\approx12.8\%$ of the final weight. The two local means are about −0.6424 and 0.6660. Giving them equal votes produces 0.0118. To [merge independently computed tiles](#ch09:the-update-rule-and-the-two-tile-spl), carry their masses along and align their references first.

From the folder containing `labs/`, run the same four terms with a deliberate mistake. The broken loop updates $m$ but omits both multiplications by $\alpha$.

``` {.bash}
python3 labs/ch11/lab.py --tile 2
python3 labs/ch11/lab.py --tile 4
```

Two tiles expose the error as **−0.013812**. One tile produces the correct answer even in the broken loop. With all four scores in hand, we use 5 from the beginning. There is no old sum to fix.

## From the Python call to the Blackwell kernel {#kf-blackwell}

The two sums explain how [FlashAttention works across generations](#ch09:compare-fa1-4). What does FA4 contribute? Blackwell can finish a matrix product so quickly that the next obstacle can be evaluating the exponentials between two products or moving operands during backward. The [FA4 paper](https://arxiv.org/abs/2603.05451) follows those costs. In the implementation, look for the decision to keep two query tiles in flight, the work that can be skipped when the reference stays fixed, and the pair of thread blocks that cooperates on the gradients.

**Which file actually runs?** The book includes two useful ways to read this code. In [`labs/ch11/cute.py`](#src-cute-L29), one thread works on a whole query. Its `l_i` is our $\ell$ and `rO` holds $U$. Search for `alpha` and find both multiplications from the pencil calculation. That [teaching kernel](#ch09:online-cute) runs forward only, walks left to right and checks sequence bounds without a causal mask. The GPU test in this chapter calls the upstream FA4 package through `labs/ch11/fa4.py`.

::: {.lab-source file="labs/ch11/cute.py" lines="29-137" title="Optional comparison · Find both running sums in the small non-causal CuTe kernel and its launcher"}
:::

For the rest of the chapter the source links use commit `a05e3822`, the revision listed in the [4.0.0b44 package provenance](https://pypi.org/project/flash-attn-4/4.0.0b44/). We follow the default BF16 path for the causal, fixed-length probe. Check the imported path printed by the driver before following a different installation. The choices below come from reading this revision. The B300 log records numerical results and times, without tracing the internal schedule.

### Which branches survive this call? {#kf-launch}

1. [`flash_attn_func`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L4074-L4160) hands the tensors to `FlashAttnFunc.apply`. Its [`forward` method](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L3686-L3766) calls `_flash_attn_fwd`, returns `out` and `lse` and saves tensors on the autograd context. This is where a later call to `torch.autograd.grad` gets its inputs.
2. [`_flash_attn_fwd`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L939-L1003) selects a configuration. The [initial tile](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L849-L865) has 128 queries by 128 keys. There are more than 128 queries and the value width is 128, so [`q_stage` becomes 2](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L1982-L2018). For this width, [causality rules out a pair of blocks for forward](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L1008-L1040). One thread block, also called a CTA, handles both stages. No paging, sparse mask or split reduction is needed.
3. On a [compilation cache](#ch13:compile-cache) miss, the interface [builds CuTe tensor views](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1363-L1402), constructs [`FlashAttentionForwardSm100`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1596-L1626) and [compiles it](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1727-L1780). The [call through the cache](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1864-L1921) passes the actual buffers. `Sm100` names the kernel family here. This path also serves the SM103 device used in our lab.

Open [`FlashAttentionForwardSm100.__call__`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L555-L634). This [CuTe host function](#ch13:decorators) sets up the device launch. The first surprise is `mV`. It starts with exactly the same shape as `mK`, yet the device sees the axes in a different order.

| Buffer | Caller’s axes | Device view before tiling | Coordinate of interest |
|:---|:---|:---|:---|
| `mQ`, `mO` | batch, token, head, feature | query, feature, head, batch | `(129, 0, 0, 0)` |
| `mK` | batch, token, head, feature | key, feature, head, batch | `(128, 0, 0, 0)` |
| `mV` | batch, token, head, feature | feature, key, head, batch | `(0, 128, 0, 0)` |
| `mLSE` | batch, head, token | query, head, batch | `(129, 0, 0)` |

Why swap those axes? The [two matrix multiply-accumulate operations](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L325-L337) each expect the second operand in the order (output column, reduction coordinate). A score column is a **key**, and that dot product sums over features. An output column is a **feature**, and the weighted average sums over keys. Calling `cute.select` on a [layout](#ch05:tensor) changes which index selects the original slot. Try the same transformation on the CPU. A second feature with a different value makes an accidental swap visible even when both tile dimensions are 128.

``` {.python numpy="kf_value_layout" title="Find the byte offset before and after the CuTe axis selection"}
import numpy as np

# Two-byte markers emulate storage width. No BF16 arithmetic here.
v = np.zeros((1, 1024, 4, 128), dtype=np.int16)
v[0, 128, 0, :2] = [2, 17]
kv = v.transpose(1, 3, 2, 0)
operand = kv.swapaxes(0, 1)
assert np.shares_memory(v, operand)
assert operand[1, 128, 0, 0] == 17
a = 128 * v.strides[1] + v.strides[3]
b = operand.strides[0] + 128 * operand.strides[1]
assert a == b == 131074
print("Feature 1 of value 128 starts at byte", b)
```

Each token occupies $4\times128\times2=1024$ bytes. Token 128 begins at byte 131,072, and feature 1 in its first head starts two bytes later. The two views agree. Now [`__call__` constructs the two MMAs](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L675-L731), builds [shared layouts](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L778-L792) and [tile copy descriptors](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L866-L920), then [launches `kernel`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1151-L1225) with the scheduler’s grid and the CTA’s thread count.

### Which warp sees the forbidden 32? {#kf-warp}

Find the [warp assignments](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L449-L467). A [warp has 32 threads](#ch01:sm-warp-simt). Sixteen warps make 512 threads in this block. Instead of executing the entire loop independently, they [divide the jobs](#ch07:warp-spec). Read the following rows in data order. The warp numbers tell you which branch of `kernel` to open.

| Warps | Job | What happens to our row |
|:---|:---|:---|
| 14 | [`load`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1709-L1736) | Move Q, K and V tiles to shared memory. |
| 12 | [`mma`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1747-L1775) | Issue the score product and later the weighted value product. |
| 0–3 and 4–7 | [`softmax_loop`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1805-L1850) | The second group handles queries 128–255 in our work tile. It excludes key 130 for query 129. |
| 8–11 | [`correction_loop`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1855-L1878) | Rescale old partial outputs when necessary and normalize the final result. |
| 13 | [`epilogue_s2g`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1786-L1801) | Write finished outputs from shared memory to global memory. |

Warp 15 is spare in this configuration. To see why our row belongs to the second softmax group, set `work_m=0` in [`work_q_block`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L108-L137). With one CTA, stage 0 takes query block 0 and stage 1 takes block 1. Within stage 1 our row is $129-128=1$. This work item has two query stages irrespective of how many key tiles it visits. For 1,024 queries there are four 256-row work items per head.

## Follow a score through both matrix products {#kf-rescale}

**Load right to left.** [TMA](#ch07:tma) copies a rectangular tile using a descriptor and coordinates. Follow [`load_K`, `load_Q` and `load_V`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2171-L2212). The last query of this work item is 255, so `n_block_max` is 2, an exclusive bound. The first K load uses block $2-1=1$, keys 128–255. The next uses block 0. The CPU trace stops its first tile at 130. All the extra positions on the GPU lie beyond our query’s causal boundary.

**Produce the raw score.** In [`mma`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2526-L2565), `pipeline_q` and `pipeline_kv` protect the inputs. After the waits, `gemm_Si[stage]` issues a [Blackwell `tcgen05` multiply](#ch08:tcgen05). One stage produces a $128\times128$ FP32 tile in [Tensor Memory](#ch08:tmem), or TMEM, the on-chip storage for the accumulators. Our row begins with **8, 24, 256**. The kernel carries the scale into softmax. The corresponding scaled scores are 1, 3 and 32.

**Find the exact place where 256 disappears.** The MMA warp signals `pipeline_s_p_o`. In [`softmax_step`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3257-L3288), the softmax threads wait on that stage and copy the scores from TMEM into registers. On this diagonal tile, [`mask_fn` runs before `update_row_max`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3332-L3357). The post-mask raw maximum is 24. A maximum taken before masking would include 256. The masked branch computes the maximum from the eligible entries in registers. Multiplying 24 by $1/8$ gives our reference 3.

**Give the same space a second job.** The [TMEM offsets](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L519-L545) are in 32-bit columns. Stage 1 starts at column 128. Two BF16 weights fit in the space of one FP32 score, so 128 weights per row need 64 columns. They fit in the upper half of the old scores. The last two regions keep the two FP32 output accumulators.

```text
TMEM columns        0 ... 127     128 ... 255     256 ... 383   384 ... 511
After QK            scores 0      scores 1        U for Q0      U for Q1
After softmax       64..127 W0    192..255 W1     U for Q0      U for Q1
                                  ↑                               ↑
                           Our weights                  Our numerator
```

In the [conversion and store](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3364-L3400), `tSrP_r2t` carries those weights back into TMEM. The kernel calls them `P`. At this point they are $W_j=e^{s_j-m}$, still **unnormalized**. The denominator continues separately through [`update_row_sum`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3429-L3437). After the weight handoff, the MMA warp [calls `gemm_pv`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2570-L2592) with `O_should_accumulate` initially false. It computes the first numerator. Our FP64 prediction for feature 0 is −0.729329.

### Can the next multiply skip the correction? {#kf-threshold}

Keys 0–127 bring the new peak 5. The earlier loop would change the reference, rescale 128 old output components per query and then add the next product. But keeping 3 as the reference for **both** tiles is also valid. Then the weight at key 1 is $e^{5-3}=7.389056$. A weight can exceed one before the division.

The [BF16 setup](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2953-L2972) gives [`SoftmaxSm100.update_row_max`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/softmax.py#L378-L403) a threshold of eight in base-two units. Why base two? The implementation evaluates $e^x=2^{x\log_2 e}$. It combines the score scale and $\log_2 e$ into `scale_log2`. With raw maxima 24 and 40, the proposed increase is

$$
(40-24)\times(1/8)\times\log_2 e \approx 2.885.
$$

This fits within eight. Keep 24 as the raw reference and set `acc_scale` to one. The threshold is a policy for deciding when to pay for correction. It does not change the visibility rule. [Polynomial evaluation of exponentials](#ch09:fa4-b300) is a separate choice. For this causal BF16 configuration on SM103 the [tuning entry](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L387-L399) sets [`ex2_emu_freq`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L704-L735) to zero.

``` {.bash}
python3 labs/ch11/trace.py
python3 labs/ch11/trace.py --score 9
python3 labs/ch11/trace.py --score 9 --width 256
```

Read the last update of each run. The CPU model keeps $m$ in scaled units and converts the **gap** to base two. The first command tries both rules. The table gives FP64 calculations rounded for display.

| Score at key 1 | Rule | Final $m$ | Last $\alpha$ | $\ell$ | $U_0$ | Output |
|---:|:---|---:|---:|---:|---:|---:|
| 5 | Always raise | 5 | 0.135335 | 1.203438 | 0.600444 | 0.498941 |
| 5 | Delay small rises | 3 | 1 | 8.892271 | 4.436716 | 0.498941 |
| 9 | Either, two tiles | 9 | 0.002479 | 1.003726 | 0.501840 | 0.499977 |
| 9 | Either, one tile | 9 | 0 | 1.003726 | 0.501840 | 0.499977 |

The second line multiplies *both* sums in the first by $e^2$. Their ratio survives. With score 9 the gap is $6\log_2 e\approx8.656$, so even the delayed rule rescales by $e^{-6}$. With a single tile there is no previous output. Both rules start directly at 9.

::: {.lab-source file="labs/ch11/trace.py" lines="13-52" title="Match each number to the CPU loop, from the first key index through the log sum"}
:::

On the GPU the row’s correction factor travels through [`sScale`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3342-L3351). Each [correction warp votes](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3587-L3614) on whether any of its rows has a scale below one. If so, [`correction_rescale`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3860-L3908) updates the old output before the next addition. Even if our own scale equals one, another row can send the whole warp through the correction branch.

[`O_should_accumulate` becomes true](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2634-L2675). The final `gemm_pv` uses the corrected old numerator and adds the last tile’s contribution. At the end, softmax can finish counting the weights while that multiply is still running. The [correction loop waits for the last output](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3659-L3719), multiplies by the reciprocal of the row sum and [converts into shared memory](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3990-L4008). The [store warp](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L4116-L4129) sends the finished tile to global memory. The [log sum](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3787-L3816) returns to natural units. Both versions give $L=5.185182$ for the original probe.

:::: {#kf-wait-test .checkpoint}
The log sum is right but the output is negative

Suppose the final denominator is 8.892271 and the output numerator is still −0.729329 for the default score. Which operation should have changed that numerator? Would inspecting only the saved log sum catch its absence?

::: solution
The numerator still describes the right tile. The left tile’s `gemm_pv` should bring it to 4.436716. Check the last multiply, its accumulation flag and the [completion signal](#ch08:commit) the reader waits for. The log sum depends on scores alone. It can pass even if the multiply by $V$ never finishes.
:::
::::

## Recover the gradients from a single log sum {#kf-gradients}

The driver sets `dout[0, 129, 0, 0] = 1`. Every other upstream derivative is zero. That asks how changing any input changes this one output. The [`backward` wrapper](#src-fa4-L61) requests gradients of `out` alone. No loss term depends directly on `lse`.

Take key 128. We threw away its fraction when we reused TMEM. We still have the query, the key and $L$. Recompute its score, apply the mask again and recover $p_{128}=e^{1-5.185182}\approx0.015219$. Adding one unit to its **value** changes the output by that fraction. Hence $dV_{128}=0.015219$ for our probe.

What if we change the **key**? Its score changes, so the share of every value changes. For our one feature, write $O=A/B$ with $A=\sum_j e^{s_j}V_j$ and $B=\sum_j e^{s_j}$. Increasing $s_j$ changes $A$ at rate $e^{s_j}V_j$ and $B$ at rate $e^{s_j}$. Differentiating the quotient gives

$$
\frac{\partial O}{\partial s_j}
= \frac{e^{s_j}V_j}{B}-\frac{A}{B}\frac{e^{s_j}}{B}
= p_j(V_j-O).
$$

This makes a useful prediction before we touch the code. Raising the score of a value above the current output must pull the output up. At key 128 the value is 2, so $dS_{128}=0.015219(2-0.498941)\approx0.022845$. Multiplying by $cQ=8/8=1$ gives $dK_{128}$. At key 129 the value is −1, so its key gradient must be negative. At key 130 both gradients must vanish.

For a vector output, take the dot product with the incoming gradient $dO$. The [same derivation](#ch09:softmax-gradient) replaces $V_j$ by $dP_j=dO\cdot V_j$ and $O$ by $\delta=dO\cdot O$. Thus $dS_j=p_j(dP_j-\delta)$. The whole row needs just one $\delta$.

``` {.python numpy="kf_gradients" title="Recompute a fraction and test the derivatives without a GPU"}
import numpy as np

k = np.full(131, -64.)
v = np.zeros_like(k)
marked = [128, 129, 0, 1, 130]
k[marked] = [1, 3, 2, 5, 32]
v[marked] = [2, -1, 4, 0.5, 9]

def run(keys, values):
    s = (8 * keys) / 8
    s[130:] = -np.inf
    lse = np.logaddexp.reduce(s)
    p = np.exp(s - lse)
    out = p @ values
    return out, p * (values - out), p   # out, dK, dV for this probe

out, dk, dv = run(k, v)
assert dk[129] < 0 and dk[130] == dv[130] == 0
np.testing.assert_allclose([dk.sum(), dv.sum()], [0, 1], atol=1e-12)
for j in marked:
    edit = np.zeros_like(k)
    edit[j] = 1e-5
    slope = (run(k + edit, v)[0] - run(k - edit, v)[0]) / 2e-5
    np.testing.assert_allclose(slope, dk[j], atol=1e-9)
print("Key 128", round(dk[128], 6), round(dv[128], 6))
```

The two sums give quick checks. Adding a constant to every visible score cannot change any probability, so the score gradients sum to zero. Here $dK=dS$ for the active feature. Adding a constant to every value moves the answer by that constant, so the value gradients sum to one. Both checks would survive an accidental permutation of keys. The individual slope checks catch it.

::: {.lab-source file="labs/ch11/trace.py" lines="55-71" title="Accumulate the two contributions to dQ and write this query’s dK and dV by key"}
:::

## Read the three parts of the CuTe backward pass {#kf-backward}

Return to [`FlashAttnFunc.backward`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L3768-L3833). Retrieve the saved tensors and take the ordinary `_flash_attn_bwd` branch. There are three places to look for an error in the gradient of query 129.

### Prepare the row and clear the accumulator {#kf-preprocess}

The interface [calls `_bwd_preprocess`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L2674-L2689) before the large matrix operations. Find the [reduction of `O` times `dO`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_preprocess.py#L452-L465). Its result `dpsum` is our $\delta$. For a one-hot `dout`, it is just the saved feature 0. The same kernel [clears the FP32 query-gradient buffer and converts the log sum](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_preprocess.py#L503-L549) to base two. A probability can now be rebuilt with `exp2` using $s_j\log_2 e-L\log_2 e$.

Why clear `dq_accum`? A single query can get contributions from several key blocks. A partial result from one block tells us nothing about which block arrived first.

### Let a pair of blocks own the keys {#kf-pair}

In forward we finished a set of **queries**. In backward we want to reuse each key across all queries that need it. The [backward configuration](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L3676-L3704) enables [two cooperating CTAs](#ch08:cta-pair) for this [128-wide head](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L3107-L3114) under the default settings. Together they cover $2\times128=256$ keys. The pair covering keys 0–255 owns both of our visible tiles. With 1,024 keys the full problem has four such groups per head.

Follow the [construction of `FlashAttentionBackwardSm100`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L2876-L2902), its [compilation](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L2907-L2942) and the [launch in `__call__`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L1452-L1547). In the device [`kernel`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L2091-L2284), warp 13 loads inputs, warp 12 handles matrix instructions, warps 4–11 run `compute_loop` and warps 0–3 reduce $dQ$. Warp 14 coordinates the exchange between blocks.

What should we expect inside `mma`? The source [defines five products](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L3205-L3309). Read the names against the coordinates of the output. The first two produce key-by-query tiles, transposed relative to the usual equations.

| Call | Mathematical result including any final scale | Axis summed over |
|:---|:---|:---|
| `mma_qk_fn` | $S^\mathsf{T}=cKQ^\mathsf{T}$ before masking | Query and key features |
| `mma_dov_fn` | $dP^\mathsf{T}=V\,dO^\mathsf{T}$ | Output features |
| `mma_pdo_fn` | $dV=P^\mathsf{T}dO$ | Queries |
| `mma_dsq_fn` | $dK=c\,dS^\mathsf{T}Q$ | Queries |
| `mma_dsk_fn` | $dQ=c\,dS K$ | Keys |

### Run all five products on two adjacent queries {#kf-five-products}

The single upstream 1 in our probe makes $dV$ particularly easy to check. It can also hide a bug. A kernel that overwrites a key gradient on the second query might look correct on a test with only one contributing query. Add a second unit gradient at query 130. Its query vector is zero in the original input, so all its scores are zero. Before running this continuation of the gradient example, predict what it adds to $dV$ at keys 128 and 130.

``` {.python numpy="kf_gradients"}
Q = np.array([[8.], [0.]])      # queries 129 and 130
K, V = k[:, None], v[:, None]
dO = np.ones((2, 1))
c = 1 / 8

# Forward values saved for the two rows.
S = c * (Q @ K.T)
S[0, 130] = -np.inf
L = np.logaddexp.reduce(S, axis=1, keepdims=True)
O = np.exp(S - L) @ V
delta = (O * dO).sum(axis=1, keepdims=True)

# Backward uses keys as rows for the first two products.
ST = c * (K @ Q.T)             # 1
ST[130, 0] = -np.inf
dPT = V @ dO.T                 # 2
PT = np.exp(ST - L.T)
dST = PT * (dPT - delta.T)
dV = PT @ dO                   # 3
dK = c * (dST @ Q)             # 4
dQ = c * (dST.T @ K)           # 5
np.testing.assert_allclose(dV[:, 0], dv + 1/131)
np.testing.assert_allclose(dK[:, 0], dk, atol=1e-12)
assert round(dQ[0, 0], 6) == -0.023596
print("New dV at keys 128 and 130", dV[[128, 130], 0].round(6))
```

The first two products produce shape `(131, 2)`. At `ST[130, 0]` the future key is forbidden. Its neighbor `ST[130, 1]` sits on the diagonal and must stay finite. The final product sums over the 131 keys and returns two query gradients. Keep these axis labels when reading the 128-wide tiles in the source.

### Overlap adjacent tiles without losing the last product {#kf-overlap}

The two-CTA branch for this width uses a [pipelined schedule](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L281-L297). In its [first iteration](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L3439-L3470), find the calls for scores, $dP$ and $dV$. Where did $P$ come from between those calls? The compute warps [reapply the mask and exponentiate the reconstructed scores](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L4482-L4558), then [subtract `dpsum` and multiply by the fraction](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L4617-L4641) to get $dS$. The matrix warp can issue the next tile’s score product while work on the current tile continues.

To form $dQ$, the two 128-key halves must meet. The compute warps [send half a tile of score gradients to the peer](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L4734-L4753) through [distributed shared memory](#ch07:cluster). The [relay warp](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L2323-L2333) waits for the copy and signals the leader. Look for the [wait before `mma_dsk_fn`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L3506-L3526). Without that dependency, the multiply could read the previous tile’s data. After the loop the [last $dK$ and $dQ$ products](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L3535-L3554) still have to run.

### Add the partial results and return to PyTorch {#kf-reduction}

For this call, the [key and value stores](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L4787-L4825) apply the score scale to $dK$ alone. The [`dQacc_reduce` path](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L5173-L5195) adds FP32 contributions into `dq_accum`. Back in [`interface.py`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L2980-L2998), `_bwd_postprocess_convert` applies the scale once and converts the query gradient to its output type.

Check that result on the CPU. The right tile contributes **−0.060357** to $dQ$ and the left contributes **+0.036760**. Adding before rounding gives **−0.023596**. Replacing `dq += part` with `dq = part` in the trace would flip the sign. The CPU shows each term separately. In the two-CTA product those same keys can contribute to a single partial result.

:::: {#kf-gradient-test .checkpoint}
Can a missing query hide in the key gradients?

In the two-query calculation $dV$ changed at every key but $dK$ stayed the same. A teammate suspects the second query was skipped in the $dK$ loop. Which one input could you change to test this?

::: solution
With $Q_{130}=0$, every key receives an extra $1/131$ in $dV$ and the extra $dK$ term vanishes because it contains $Q_{130}$. Set `Q[1, 0] = 0.125` and recompute both passes. Now key 130 has a finite positive probability and its value 9 exceeds the row average. Its $dK$ must be positive. The two assertions comparing against the zero-query case should now fail.
:::
::::

## Check the saved output before timing the call {#kf-checks}

Run the CPU tests first from the repository root with NumPy and pytest. One test perturbs every entry of a small example with different query and value widths. That exposes transposes that a square $128\times128$ tile can hide.

``` {.bash}
python3 -m pytest -q exercises/test_fa4_path.py
```

On a Blackwell GPU, use the [FA4 lab setup](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch11#run-flashattention-4-on-b300). The recorded runs used a B300 SXM6 PC, CUDA 13.0, PyTorch `2.11.0+cu130`, `nvidia-cutlass-dsl` 4.9.0 and `flash-attn-4` 4.0.0b44. The [driver](#src-fa4-L114) prints the device, package versions and import path.

``` {.bash}
python3 labs/ch11/fa4.py --probe
python3 labs/ch11/fa4.py --dense --seqlen 513
python3 labs/ch11/fa4.py --bench
```

The probe prints these selected entries. For $O$, use `out[0, 129, 0, 0]`. For the log sum, use `lse[0, 0, 129]`. Only the latter has token as its last index.

| Quantity | NumPy in FP64 | Recorded B300 probe |
|:---|---:|---:|
| Output feature 0 | 0.498941 | 0.498046875 |
| Log sum | 5.185182 | 5.185182571 |
| $dV$ at key 128 | 0.015219 | 0.015198 |
| $dK$ at key 128 | 0.022845 | 0.022827 |
| $dK$ at key 1 | 0.000880 | 0.001625 |
| $dK$ and $dV$ at key 130 | 0 | 0 |

**Why does the key 1 gradient move so much?** Look at the subtraction in $dS$. The value at key 1 is 0.5. The exact calculation leaves a difference near 0.001059. Substituting the stored output gives $0.5-0.498046875=0.001953125$. Holding the probability fixed at 0.830953 predicts 0.001623, close to the observed 0.001625. This isolates one effect of rounding. Other operations also round.

Try an input that makes this especially visible. Add 1 to every value. The probabilities stay fixed. The exact output goes up by 1 and every $V_j-O$ stays the same. What if backward reads the output rounded to BF16? Immediately below 0.5 the spacing is $2^{-9}$, and near 1.5 it is $2^{-7}$. The extra spacing can erase the small difference completely.

``` {.python numpy="kf_saved_output" title="Isolate rounding of the saved output while holding all probabilities fixed"}
import numpy as np

s = np.array([1., 3., 2., 5.])
v = np.array([2., -1., 4., 0.5])
p = np.exp(s - np.logaddexp.reduce(s))
out = p @ v

def gradient(shift, spacing):
    saved = np.rint((out + shift) / spacing) * spacing
    return p[-1] * (v[-1] + shift - saved)

np.testing.assert_allclose(v - out, (v + 1) - p @ (v + 1))
assert round(gradient(0, 2**-9), 6) == 0.001623
assert gradient(1, 2**-7) == 0
print("Estimated dK at key 1", gradient(0, 2**-9), gradient(1, 2**-7))
```

The last line is a prediction for rounding the saved scalar alone. To evaluate the actual implementation, [`reference`](#src-fa4-L31) starts from the same BF16 inputs, builds the full score matrix in FP32 and lets PyTorch differentiate it. [`check`](#src-fa4-L68) compares every element of $O,L,dQ,dK,dV$. The lab allows absolute error $10^{-3}$ for $L$. Each other tensor must pass both an elementwise test with absolute and relative tolerances of 0.02 and a relative L2 error limit of 2.5%. The probe’s largest relative L2 error among the three gradients was 1.191% for $dQ$.

::: {.lab-source file="labs/ch11/fa4.py" lines="31-46" title="Build the full FP32 reference from the original rounded inputs"}
:::

::: {.lab-source file="labs/ch11/fa4.py" lines="68-81" title="Check shapes and compare all five tensors"}
:::

**Why run 513 next?** Four full 128-key tiles leave exactly one key in a fifth. Turning off causality lets even query 0 use that last key. A failure here with a pass at 512 points toward a length check. A failure confined to the marked future key points toward the diagonal mask. The [three recorded comparisons](#fa4-run) passed. The quadratic reference limits the driver to 4,096 tokens.

**What do the timings cover?** The final command restores causal attention with random BF16 inputs of shape `(1, 1024, 4, 128)`, seed 0 and scale $1/\sqrt{128}$. After ten warm-ups, [CUDA events](#ch11:measure) on the current stream bracket twenty calls at a time. The median of eleven such per-call samples was **61.98 µs forward** and **485.50 µs backward**. Backward repeatedly uses one saved graph with `retain_graph=True`. The reference runs outside both intervals. These are call times, including possible gaps between kernels. To explain them, inspect the [stream timeline](#ch11:tools) for the preprocessing, matrix work, reductions and conversion we just followed.

::: {.lab-source file="labs/ch11/fa4.py" lines="84-101" title="Time one callable after warm-up with stream events"}
:::

::: {.lab-source file="labs/ch11/fa4.py" lines="114-158" title="Read the driver from input construction to the two timed calls"}
:::

When only one number looks wrong, start with the first intermediate that distinguishes the causes. An output near 9 calls for the masked score at key 130. A correct log sum with a negative output calls for the last value multiply. A positive query gradient calls for the missing negative partial sum. And when key 1’s gradient nearly doubles, print the saved output with enough digits to see what backward actually subtracted.
