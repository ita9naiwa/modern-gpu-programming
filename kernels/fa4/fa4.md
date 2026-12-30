# FlashAttention-4 {#kernel-fa4}

::: chapterlead
Why does query 129 give 0.498941 in FP64 and 0.499056 on a B300? Follow the scores and weights through Tensor Memory between two Tensor Core products.
:::

## What does the FA4 call compute for token 129? {#kf-row}

For query 129, the **causal mask** admits keys 0 through 129. Key 130 has the highest score (32) and a distinctive value (9). Neither should affect the result.

[`fa4_simple.py`](#src-fa4_simple-L202) in `kernels/fa4/fa4_simple.py` runs [FlashAttention-4](https://arxiv.org/abs/2603.05451) stages sequentially with Blackwell’s data path and delayed correction. As in the [two-token head](#one-head), a [projection](#kernel-matmul) supplies Q, K and V. Here one head spans 131 tokens of width 64.

``` {.python title="Follow the call in main"}
args = [from_dlpack(x, assumed_align=16) for x in (q, k, v.T, out, lse)]
run = cute.compile(launch, *args, n)
# Fill q, k and v with the test case.
run(*args, n)
```

The [second product](#kf-products) uses `v.T`. Trace `out[129, 0]` through [the kernel](#kf-simple), then [check](#kf-simple-check) all 131 outputs and log sums.

With 128 keys per tile, query 127 sees one tile, query 128 sees one extra key and query 129 sees two. Key 130 tests masking *inside* a tile the kernel must read.

```text
Key index     0    1       2 ... 127  | 128  129   130   padding
Query 127     yes  yes     yes        |  ·    ·     ·      ·
Query 128     yes  yes     yes        | yes   ·     ·      ·
Query 129     yes  yes     yes        | yes  yes    ·      ·
                                       └─ first tile ─┘
```

For $D=64$, set query feature 0 to 8 and all others to zero. Then $s_j=Q_{129}\cdot K_j/8=K_{j,0}$.

The first [matrix product](#gemm-start) multiplies a $1\times64$ query by the $64\times131$ key transpose. The [input loop](#src-fa4_simple-L225) makes all 131 scores easy to predict.

| Key $j$ | Score $K_{j,0}$ | Value $V_{j,0}$ | Visible to query 129? |
|:---|---:|---:|:---|
| 0 | 2 | 4 | Yes |
| 1 | 5 | 0.5 | Yes |
| 2–127 | −64 | 0 | Yes |
| 128 | 1 | 2 | Yes |
| 129 | 3 | −1 | Yes |
| 130 | 32 | 9 | No |

## Where must the mask act? {#kf-mask}

For stability, [softmax](#ch09:safe-softmax-and-the-problem) subtracts the largest eligible score $m$. The common factor $e^{-m}$ cancels in the ratio.

Set a forbidden score to $-\infty$ before finding that maximum. Its exponential is zero. The second matrix product now sums over **keys**.

For query 129 the largest eligible score is $m=5$. The four largest terms account for almost the entire denominator,

$$
\ell=e^{2-5}+1+e^{1-5}+e^{3-5}+126e^{-69}\approx1.203438.
$$

Key 128 gets $e^{-4}/\ell\approx0.015219$ of the total. Its value is 2, so it adds about 0.030439 to the answer.

| Key | Score before masking | Probability | Value | Contribution to feature 0 |
|---:|---:|---:|---:|---:|
| 0 | 2 | 0.041371 | 4 | 0.165483 |
| 1 | 5 | 0.830953 | 0.5 | 0.415476 |
| 128 | 1 | 0.015219 | 2 | 0.030439 |
| 129 | 3 | 0.112457 | −1 | −0.112457 |
| 130 | 32 | 0 | 9 | 0 |

The full probability row sums to one before rounding. Adding the last column gives **0.498941**. Equivalently we can divide once, after summing the weighted values.

$$
U_0=4e^{-3}+0.5+2e^{-4}-e^{-2}\approx0.600444,\qquad
O_{129,0}=U_0/\ell\approx0.498941.
$$

The other result, `lse`, is the **logsumexp** $L=\ln\sum_j e^{s_j}$. Our scaled weights sum to $\ell=\sum_j e^{s_j-m}$, so $L=m+\ln\ell\approx5+\ln(1.203438)\approx5.185182$.

| Value at key 130 | Unmasked output |
|---:|:---|
| 0 | $0.600444/(1.203438+e^{27})\approx1.13\times10^{-12}$ |
| 9 | $(0.600444+9e^{27})/(1.203438+e^{27})\approx9$ |

:::: {#kf-mask-test .checkpoint}
Change one visible score, then admit the future key

Raise key 1’s score from 5 to 9. Keep its value at 0.5. Which way should the output move? Now allow key 130 as well. Does raising the visible score protect the row against this leak?

::: solution
The answer moves closer to 0.5, from 0.498941 to 0.499977. The higher score gives key 1 more weight. Admitting key 130 still brings the output to 9 at six decimals. Its score of 32 wins by 23 even against the improved key. Restore the mask and score 5 for the next calculation.
:::
::::

## How can we discard scores before the last key arrives? {#kf-online}

Four heads at 1,024 tokens need $4\times1024^2\times4=16$ MiB for FP32 scores and as much for probabilities. At eight times the length each takes 1 GiB. FlashAttention [reuses on-chip tiles](#ch09:memory-bound) before all keys have arrived.

The [load loop](#src-fa4_simple-L138) starts at the right edge of the allowed range. We see keys 128 and 129 first. Use 3 as the reference. The weights are $e^{-2}$ and 1. With values 2 and −1, the two sums worth keeping are

$$
\ell=e^{-2}+1=1.135335,\qquad U=2e^{-2}-1=-0.729329.
$$

The partial result is −0.642391. Keys 0–127 raise the maximum from 3 to 5. The discarded weight of key 128 must change from $e^{-2}$ to $e^{-4}$.

Every old term gains the same factor $\alpha=e^{3-5}$. Apply it once to $\ell$ and once per component of $U$. Correcting all 64 components costs enough that the kernel sometimes [defers the switch](#kf-delay).

| Moment | Reference in use | Weight sum $\ell$ | Weighted sum $U_0$ |
|:---|---:|---:|---:|
| After keys 128 and 129 | 3 | 1.135335 | −0.729329 |
| Convert old sums to the new reference | 5 | 0.153651 | −0.098704 |
| Add contributions from keys 0–127 | 5 | 1.203438 | 0.600444 |

Divide once. The quotient returns to **0.498941**. This is [online softmax](#ch09:online-softmax).

The first tile carries only $0.153651/1.203438\approx12.8\%$ of the weight. Averaging −0.6424 and 0.6660 gives 0.0118. To [merge tiles](#ch09:the-update-rule-and-the-two-tile-spl), align their references and weight by mass.

``` {.bash}
python3 kernels/fa4/trace.py --tile 2
python3 kernels/fa4/trace.py --tile 4
```

Two tiles expose the error as **−0.013812**. One tile produces the correct answer even in the broken loop.

## Read both Tensor Core products in one kernel {#kf-simple}

The [teaching kernel](#src-fa4_simple-L157) uses TMA to stage Q, K and V. The first Tensor Core product reduces over 64 features and writes scores to TMEM. After completion, CUDA threads mask the scores and update the row statistics. They pack the weights into FP16 for the second product, which reduces over keys and accumulates into FP32.

At query 129, the raw score of 256 for key 130 must disappear before the maximum. The first visible tile sets reference 3. Raising it to 5 would require rescaling 64 numerator components. The [delayed correction](#kf-delay) keeps 3 because $(5-3)\log_2 e$ is below eight. A score of 9 crosses that threshold.

When the reference changes, rescale both the old numerator and denominator before adding the new tile. Only the product with V uses rounded weights. Finish by dividing each numerator component by the FP32 denominator and saving the log sum.

Between [the two calls](#src-fa4_simple-L157) in `fa4_simple.py`, the kernel converts scores to weights for the next matrix instruction.

```text
     global Q, K, V
            │ TMA copies
            ▼
   shared Q, K ──► Tensor Cores · QKᵀ ──► S in TMEM
                                               │ read one row
                                               ▼
                                registers · mask, max, exp, sum
                                  │                  │
                          correct old U          pack P into TMEM
                                  │                  │
                                  ▼                  ▼
   shared V ─────► Tensor Cores · U ← αU + PV ◄──────┘
                                  │
                          U stays in TMEM
                                  │ after the last tile
                                  ▼
                       registers · divide by ℓ ──► global O
```

CUDA threads scale the old numerator by $\alpha$ before Tensor Cores add $PV$. This version waits for each asynchronous result before use. The [optimized kernel](#kf-blackwell) overlaps independent work.

::: {.lab-source file="kernels/fa4/fa4_simple.py" lines="1-243" title="The entire Blackwell forward pass · two MMAs, TMEM, launch and FP64 checks"}
:::

### Who owns query 129? {#kf-owner}

[The launch](#src-fa4_simple-L48) assigns a block, also called a CTA, to 128 queries. That height matches the first dimension of both matrix instructions. With 131 tokens, the grid needs $\lceil131/128\rceil=2$ blocks. Each block uses 128 threads, four warps of 32. We chose that count so the four warps together can [read all 128 TMEM lanes](#ch08:access-rule-a-warp-sees-only-its-own). Tile height and thread count agree here for two different reasons.

```text
                              TMEM row    thread for the softmax
block 0     queries   0–127    0–127              0–127
block 1     query       128        0                  0
            query       129        1                  1   ◄ follow this row
            query       130        2                  2
            padding 131–255    3–127              3–127
```

For [the row operations](#src-fa4_simple-L101) pick block 1, thread 1. Its row is $1\times128+1=129$. For the matrix products follow warp 0, which issues work for the **entire tile**. Thread 1 will see the completed row when the warps load it from TMEM. Threads handling padding still participate in warp operations and barriers. Only the [final global stores](#src-fa4_simple-L193) exclude those threads.

### Where do the four and eight multiplies come from? {#kf-products}

[Look at the two MMA definitions](#src-fa4_simple-L33). An MMA computes a matrix multiply and can add its result to an existing accumulator. Read each shape in $(M,N,K)$ order. The first two numbers are the height and width of the answer. The third counts the terms consumed from each dot product per instruction.

| Product | Dot product sums over | Shape of one full update | One `tcgen05.mma` | Instructions per tile |
|:---|:---|:---|:---|:---|
| $S=QK^T$ | 64 features | $(128,128,64)$ | $(128,128,16)$ | $64/16=4$ |
| $U\mathrel{+}=PV$ | 128 keys | $(128,64,128)$ | $(128,64,16)$ | $128/16=8$ |

**Why pass `v.T` if the formula says $PV$?** CuTe describes the right operand as $(N,K)$, where $K$ here names the reduction axis. For $QK^T$ the stored key matrix already has shape `(keys, features)`. For $PV$ the instruction wants `(features, keys)`. [The caller](#src-fa4_simple-L213) changes the view so that `Vt[d,j]` and `V[j,d]` address the same element.

### Give three tensors a single allocation {#kf-tmem}

A [TMEM column](#ch08:tmem) holds one 32-bit word for each of 128 lanes. We need space for one block.

```text
             0                             128            192            256
             ┌───────────────────────────────┬──────────────┬──────────────┐
one lane     │ S   128 FP32 scores           │ P   128 FP16 │ U    64 FP32 │
             └───────────────────────────────┴──────────────┴──────────────┘
all lanes          128 columns · 64 KiB        64 · 32 KiB    64 · 32 KiB
```

[Allocate 256 columns](#src-fa4_simple-L117). That gives $128\times256\times4=131{,}072$ bytes. A single block uses these same regions for every key tile. It can replace $S$ and $P$ on each trip. $U$ must survive. The two scalars $m$ and $\ell$ stay with the thread responsible for the row. The allocator uses a named barrier to share the base pointer. [Releasing the allocation permit](#ch08:allocation-rules-one-warp-a-power-of) lets another allocation proceed. The column storage remains ours until `free`.

Two lines answer a useful debugging question. **How does the second MMA know where the threads wrote the weights?**

``` {.python title="Two views of the same TMEM columns"}
packed = cute.make_tensor(base + 128, numerator.layout)
P = cute.make_tensor(cute.recast_ptr(base + 128, dtype=Float16), p_fragment.layout)
```

In [the file](#src-fa4_simple-L128), `packed` has the same 128-by-64 **word layout** as the numerator, at a different address. The store sees 64 words per lane. The multiply sees 128 halves. We add 128 to the FP32 pointer **before** changing its type. The fragment tells the instruction how to index its operand. Binding the right pointer tells it which data to use. If those views disagree, the softmax can produce a perfect log sum while the output is completely wrong.

### Why does the first copy wait for 49,152 bytes? {#kf-load}

[The Tensor Memory Accelerator](#ch07:tma), abbreviated TMA, moves rectangles between global and shared memory. TMEM holds the matrix operands and results described above. Distinguish the copy engine from the storage by following a single key. TMA brings key 130 to shared memory. That key’s dot product will later occupy a slot in TMEM.

The launcher [chooses each operand layout and builds three copy descriptors](#src-fa4_simple-L39). Each descriptor gives TMA the global extent and strides, tile size and [shared-memory swizzle](#ch06:tma-modes). Only Q, K and V get [shared allocations](#src-fa4_simple-L105).

Each input tile contains $128\times64$ FP16 elements, or 16,384 bytes. The [reverse loop](#src-fa4_simple-L138) begins at `left = block + 1` and subtracts one before each trip.

| Trip | Keys requested | What TMA copies | Bytes expected by `ready` | Phase to wait on |
|---:|:---|:---|---:|---:|
| 1 | 128–255 | Q, K, V | $3\times16{,}384=49{,}152$ | 0 |
| 2 | 0–127 | K, V | $2\times16{,}384=32{,}768$ | 1 |

[One elected thread](#src-fa4_simple-L144) announces the total to an [`mbarrier`](#ch07:mbarrier). The [`fetch` helper](#src-fa4_simple-L53) groups the operand’s tile modes, partitions a source and destination for one CTA and issues the copy into stage 0. `ready` tracks completed bytes. Even the first trip uses the full tile sizes. [Out-of-bounds entries are zero-filled](#tma-box-constraints). To measure the bytes actually read from DRAM, we would need a memory counter.

A padded key has dot product zero. Its unmasked exponential would still be positive.

### The first product writes a 256 that must disappear {#kf-score}

Follow [`multiply(qk, …)`](#src-fa4_simple-L157) for query 129. Its first three raw dot products against keys 128–130 are 8, 24 and **256**. Warp 0 issues the four pieces of $QK^T$. The [`ACCUMULATE` flag](#ch08:tcgen05) in [`multiply`](#src-fa4_simple-L61) starts false on every new score tile.

The instructions return before the matrix result is ready. [`tcgen05.commit`](#ch08:commit) arranges a signal on the `done` barrier when the issued work completes. All four warps wait. The fence after the wait orders later TMEM accesses. See the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) examples in §9.7.18.6.4 for the ordering between different threads.

[`read_rows`](#src-fa4_simple-L75) uses `Ld32x32bOp` with repetition 16. One warp reads 16 consecutive 32-bit words from each of its 32 lanes per instruction. Eight such loads cover a 128-score row. `get_slice(tid)` assigns the register view. The identity tensor supplies coordinates so we can size that view without reading any extra data.

For thread 1 the scale $1/8$ turns 8 and 24 into 1 and 3. The third key fails [`left * TILE + j <= row`](#src-fa4_simple-L161).

### Which rows need their old numerator back? {#kf-delay}

The [correction branch](#src-fa4_simple-L165) starts with an empty denominator and a very negative reference. On the first trip, `exp(m - peak)` rounds to zero.

Our pencil calculation raised the reference from 3 to 5 immediately. But the result is a ratio. Keeping 3 for **both** tiles also works. In those units the largest weight is $e^{5-3}=7.389056$. Unnormalized weights can exceed one. We need to bound how much larger they may become before storing them in FP16.

The [FA4 path we study](#kf-threshold) allows eight doublings. Here the scores already include the attention scale.

| Score at key 1 | Rise from 3 in doublings | New reference | What to do with $\ell$ and $U$ |
|---:|---:|---:|:---|
| 5 | $2\log_2 e \approx 2.89$ | 3 | Keep both |
| 9 | $6\log_2 e \approx 8.66$ | 9 | Multiply both by $e^{-6}$ |

`ell` is a scalar in the thread. The old $U$ is in TMEM, whose load and store instructions involve a whole warp. [`vote_any_sync`](#src-fa4_simple-L172) lets the warp skip the trip if no lane needs a correction.

:::: {#kf-shift-test .checkpoint}
What if every visible score rises by 2?

Add 2 to all the visible scores of query 129. Predict the output, log sum and correction branch for the original score-5 case.

::: solution
The raw exponential weights grow by $e^2$. The unrounded answer stays near 0.498941 and the natural log sum grows by 2 to about 7.185182. The peaks move from 3 and 5 to 5 and 7. Their difference stays 2. The stored weights relative to the reference also stay the same, so our FP16 path still gives about 0.499056.
:::
::::

### The second product reads the weights out of TMEM {#kf-packing}

[Trace one weight](#src-fa4_simple-L177). Key 128 contributes $e^{-2}=0.13533528\ldots$ to `ell` in FP32. Converting the same number to FP16 gives 0.1353759765625. Its neighbor has weight 1. The [store helper](#src-fa4_simple-L88) writes those two halves into the first 32-bit word of the P region in TMEM lane 1.

```text
key within tile          0              1             2              3
FP16 value             0.135376        1.0           0.0            0.0
32-bit store            └── column 128 ──┘            └── column 129 ──┘
reason                                              future         padding
```

`Float16(w)` changes the value by rounding. `recast_tensor(weights, Float32)` only changes how the same bits are grouped for the store.

[`multiply(pv, …)`](#src-fa4_simple-L189) reads P directly from TMEM and V from shared memory. The first tile starts a fresh $U$. The first component becomes $2\times0.1353759765625-1=-0.729248046875$. On every subsequent tile, `not first` is true. That single flag keeps the old, possibly corrected $U$ in the first MMA of the next tile. Resetting the accumulator here loses the whole contribution of keys 128 and 129.

:::: {#kf-tmem-test .checkpoint}
When the next score arrives, what can we overwrite?

Stop just after the second $QK^T$. Which old values must still exist for the result to be right? Can we replace the previous weights even if the maximum rises?

::: solution
Only the numerator in columns 192–255 and the two scalars $m$ and $\ell$ still matter. The first value product has consumed the old P. On the score-9 path the previous numerator must become $e^{-6}$ times its old value. Its individual weights are already gone.
:::
::::

[The final load](#src-fa4_simple-L192) reads 64 words per lane. For a real row, divide all 64 components by the same `ell` and save $m+\ln\ell$. The final block barrier keeps the allocation alive until the readers are done. The last call releases all 256 columns.

## Why does the GPU print 0.499056? {#kf-simple-check}

If the log sum matches 5.185182, check weight rounding. At score 5, $[e^{-1},e^2]$ rounds to $[0.367919921875,7.390625]$ for the FP16 product.

Start with the first tile’s [rounded numerator](#kf-packing). Add the two products for keys 0 and 1, keeping 3 as the reference throughout.

$$
\begin{aligned}
U_0 &= -0.729248046875+4(0.367919921875)+0.5(7.390625)\\
    &=4.437744140625,\\
\ell &\approx e^{-2}+1+e^{-1}+e^2\approx8.892271.
\end{aligned}
$$

Their ratio gives **0.499056**. The [unrounded calculation](#kf-mask) gives 0.498941.

Check both [correction branches](#kf-delay) by changing the last score from 5 to 9. In the score-9 case, rescale both old sums by $e^{-6}$.

The [scalar calculation](#src-trace-L12) keeps the sums in Python floats and rounds only the weights that multiply V. Raising the future score to 1,000 leaves the same six digits. If key 130 reaches the maximum before the mask takes effect, even those first two displayed sums can change.

``` {.bash}
python3 kernels/fa4/trace.py
python3 kernels/fa4/trace.py --future 1000
python3 kernels/fa4/trace.py --score 9
```

### Run the same head on Blackwell {#kf-run}

At threshold 8 the reference stays at 3 for score 5 and jumps to 9 for score 9. Then run the single-file teaching kernel with CUDA, PyTorch and [CuTe DSL 4.9.0](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/kernels/fa4#gpu-setup). It uses the DSL’s NVVM bindings for the ordering fences and requires a [data-center Blackwell GPU](#ch08:sm103) with compute capability 10.0 or 10.3.

``` {.bash}
python3 kernels/fa4/fa4_simple.py
```

[The driver](#src-fa4_simple-L218) reuses the compiled kernel for both probes and a seeded random input. Before each launch, it fills the destinations with NaNs. Otherwise an unwritten entry could happen to contain the correct number from a previous launch. Here is the output on a B300 with PyTorch 2.11.0 and CUDA 13.0.

```text
score=5  O[129,0]=0.499056  LSE=5.185183  PASS
score=9  O[129,0]=0.499976  LSE=9.003719  PASS
random  O[129,0]=-0.009579  LSE=5.396596  PASS
```

A single printed entry can hide an error. [The check](#src-fa4_simple-L232) builds a dense FP64 reference, masks the upper triangle and casts the results to FP32.

Lengths 127, 128 and 129 test a single invalid row, a full block and one live row in a new block. These require a separate driver.

### Verify both instructions in the compiled kernel {#kf-instructions}

Run [the dump option](#src-fa4_simple-L214) in a clean working directory with the CUDA toolkit available. PTX is the virtual instruction text.

``` {.bash}
python3 kernels/fa4/fa4_simple.py --dump
grep -E 'tcgen05\.(mma|ld\.|st\.|commit|fence)' fa4-dump/*.ptx
nvdisasm fa4-dump/*.cubin | grep -E 'UTCHMMA|LDTM|STTM|UTMALDG'
```

In the B300 binary, find the first operand after `UTCHMMA`. The two groups of instructions correspond exactly to the [two reduction lengths](#kf-products).

| In the compiled loop body | Count | What to look for |
|:---|---:|:---|
| `UTCHMMA gdesc[…], gdesc[…]` | 4 | Q and K are both described by shared-memory descriptors. |
| `UTCHMMA tmem[…], gdesc[…]` | 8 | P comes from TMEM, V from shared memory. |
| `LDTM.x16`, `STTM.x16` | 16 loads, 8 stores | Read scores and the numerator, write packed weights and corrected rows. |
| `UTMALDG.2D` | 3 | The copy sites for Q, K and V. |

These are static counts in one build. For instance, a branch may skip the correction loads, and only the first trip loads Q. The program is a single-stage teaching implementation. We have verified its answers and instruction paths. The [timing results below](#kf-checks) belong to the upstream implementation.

If you can explain why P starts at column 128, why $U$ survives the next $QK^T$, and why only $O$ shifts after we round P, you have traced both products all the way through. [Try the boundary problem](#path-attention-test) or continue with the optimized kernel.

## Optional deep dive · The optimized FA4 call {#kf-blackwell}

The [upstream driver](#src-fa4-L114) uses BF16 tensors of shape `(1, 1024, 4, 128)` and fixes the scale at $1/8$ to preserve the original scores. With two 128-row query stages, query 129 is row 1 of stage 1. Separate warps handle transfers, MMA, softmax and correction.

The recorded B300 result is 0.498046875. Keep it distinct from the teaching kernel’s 0.499056. Backward uses the saved output, so this rounding difference matters.

`kernels/fa4/fa4.py` calls upstream FA4 with 128 BF16 features. It overrides the default $1/\sqrt{128}$ scale with $1/8$ to preserve the probe scores and supplies a unit gradient at the same output feature.

``` {.python title="The two calls in kernels/fa4/fa4.py"}
out, lse = forward(q, k, v, causal, scale)
dq, dk, dv = backward(out, q, k, v, dout)
```

Start in [`main`](#src-fa4-L114) in `kernels/fa4/fa4.py`. The `--probe` switch calls [`set_probe`](#src-fa4-L14) to replace random data with a case we can solve by hand. The driver enables gradients for `q`, `k` and `v`. Its [two wrappers](#src-fa4-L49) call `flash_attn_func` and then PyTorch autograd. In the first wrapper, `num_splits=1` lets one owner finish each query without a [merge across groups of keys](#ch09:split-kv).

::: {.lab-source file="kernels/fa4/fa4.py" lines="49-65" title="Call the upstream CuTe forward path and request the three input gradients"}
:::

| Start here | Follow this value |
|:---|:---|
| [`fa4.py`](#src-fa4-L14) | The three indices 128, 129 and 130 in the probe become three neighboring scores. |
| [`interface.py` and `config.py`](#kf-launch) | The shape and `causal=True` select a tile layout and a compiled function. |
| [`flash_fwd_sm100.py`](#kf-warp) and [`softmax.py`](#kf-threshold) | A raw dot product becomes a weight. A correction may have to reach the old output before the next multiply. |
| [`flash_bwd_preprocess.py`](#kf-preprocess) and [`flash_bwd_sm100.py`](#kf-pair) | The saved output and log sum suffice, together with the inputs and upstream gradient, to reconstruct the three derivatives. |
| [`fa4.py` again](#kf-checks) | Compare those values with a full PyTorch calculation on the same inputs. |

The GPU test uses tensors with shape `(1, 1024, 4, 128)`. That gives us one sequence of 1,024 tokens, four heads and 128 features per head. We want to explain `out[0, 129, 0, 0]`. The CPU reference gives **0.498941**. A recorded B300 run gives **0.498046875**.

::: {.lab-source file="kernels/fa4/fa4.py" lines="14-28" title="Embed the five marked positions in the GPU inputs and select a single output to differentiate"}
:::

The [online sums](#ch09:compare-fa1-4) persist across generations. The [FA4 paper](https://arxiv.org/abs/2603.05451) examines two Blackwell bottlenecks, exponentials between matrix products and operand movement during backward.

For the rest of the chapter the source links use commit `a05e3822`, the revision listed in the [4.0.0b44 package provenance](https://pypi.org/project/flash-attn-4/4.0.0b44/). We follow the default BF16 path for the causal, fixed-length probe.

### Which branches survive this call? {#kf-launch}

1. [`flash_attn_func`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L4074-L4160) hands the tensors to `FlashAttnFunc.apply`. Its [`forward` method](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L3686-L3766) calls `_flash_attn_fwd`, returns `out` and `lse` and saves tensors on the autograd context. This is where a later call to `torch.autograd.grad` gets its inputs.
2. [`_flash_attn_fwd`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L939-L1003) selects a configuration. The [initial tile](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L849-L865) has 128 queries by 128 keys. There are more than 128 queries and the value width is 128, so [`q_stage` becomes 2](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L1982-L2018). For this width, [causality rules out a pair of blocks for forward](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L1008-L1040). One thread block, also called a CTA, handles both stages. No paging, sparse mask or split reduction is needed.
3. On a [compilation cache](#ch13:compile-cache) miss, the interface [builds CuTe tensor views](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1363-L1402), constructs [`FlashAttentionForwardSm100`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1596-L1626) and [compiles it](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1727-L1780). The [call through the cache](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1864-L1921) passes the actual buffers. `Sm100` names the kernel family here. This path also serves the B300 (SM103).

Open [`FlashAttentionForwardSm100.__call__`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L555-L634). This [CuTe host function](#ch13:decorators) sets up the device launch.

| Buffer | Caller’s axes | Device view before tiling | Coordinate of interest |
|:---|:---|:---|:---|
| `mQ`, `mO` | batch, token, head, feature | query, feature, head, batch | `(129, 0, 0, 0)` |
| `mK` | batch, token, head, feature | key, feature, head, batch | `(128, 0, 0, 0)` |
| `mV` | batch, token, head, feature | feature, key, head, batch | `(0, 128, 0, 0)` |
| `mLSE` | batch, head, token | query, head, batch | `(129, 0, 0)` |

The [two matrix multiply-accumulate operations](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L325-L337) each expect the second operand in the order (output column, reduction coordinate). A score column is a **key**, and that dot product sums over features. An output column is a **feature**, and the weighted average sums over keys. Calling `cute.select` on a [layout](#ch05:tensor) changes which index selects the original slot.

| View | Coordinate | Byte offset |
|:---|:---|:---|
| Caller | `V[0, 128, 0, 1]` | $128\times1024+1\times2=131{,}074$ |
| MMA operand | `mV[1, 128, 0, 0]` | $1\times2+128\times1024=131{,}074$ |

Now [`__call__` constructs the two MMAs](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L675-L731), builds [shared layouts](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L778-L792) and [tile copy descriptors](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L866-L920), then [launches `kernel`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1151-L1225) with the scheduler’s grid and the CTA’s thread count.

### Which warp sees the forbidden 32? {#kf-warp}

Find the [warp assignments](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L449-L467). A [warp has 32 threads](#ch01:sm-warp-simt). Sixteen warps make 512 threads in this block. Instead of executing the entire loop independently, they [divide the jobs](#ch07:warp-spec).

| Warps | Job | What happens to our row |
|:---|:---|:---|
| 14 | [`load`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1709-L1736) | Move Q, K and V tiles to shared memory. |
| 12 | [`mma`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1747-L1775) | Issue the score product and later the weighted value product. |
| 0–3 and 4–7 | [`softmax_loop`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1805-L1850) | The second group handles queries 128–255 in our work tile. It excludes key 130 for query 129. |
| 8–11 | [`correction_loop`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1855-L1878) | Rescale old partial outputs when necessary and normalize the final result. |
| 13 | [`epilogue_s2g`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L1786-L1801) | Write finished outputs from shared memory to global memory. |

Warp 15 is spare in this configuration. To see why our row belongs to the second softmax group, set `work_m=0` in [`work_q_block`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L108-L137).

## Follow a score through both matrix products {#kf-rescale}

Process keys 128–255 first, masking all keys above 129. The two surviving scores are 1 and 3. The kernel can reuse score storage for weights once the softmax readers have consumed it. Keys 0–127 then raise the peak to 5.

With reference 3 retained, the old numerator stays in place. The new weights may exceed one. Check that the correction signal and the next value product agree on the reference before interpreting the contents of TMEM.

**Load right to left.** [TMA](#ch07:tma) copies a rectangular tile using a descriptor and coordinates. Follow [`load_K`, `load_Q` and `load_V`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2171-L2212).

**Produce the raw score.** In [`mma`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2526-L2565), `pipeline_q` and `pipeline_kv` protect the inputs. After the waits, `gemm_Si[stage]` issues a [Blackwell `tcgen05` multiply](#ch08:tcgen05). One stage produces a $128\times128$ FP32 tile in [Tensor Memory](#ch08:tmem), or TMEM, the on-chip storage for the accumulators.

**Find the exact place where 256 disappears.** The MMA warp signals `pipeline_s_p_o`. In [`softmax_step`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3257-L3288), the softmax threads wait on that stage and copy the scores from TMEM into registers. On this diagonal tile, [`mask_fn` runs before `update_row_max`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3332-L3357).

**Give the same space a second job.** The [TMEM offsets](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L519-L545) are in 32-bit columns. Stage 1 starts at column 128.

```text
TMEM columns        0 ... 127     128 ... 255     256 ... 383   384 ... 511
After QK            scores 0      scores 1        U for Q0      U for Q1
After softmax       64..127 W0    192..255 W1     U for Q0      U for Q1
                                  ↑                               ↑
                           Our weights                  Our numerator
```

In the [conversion and store](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3364-L3400), `tSrP_r2t` carries those weights back into TMEM. The kernel calls them `P`. At this point they are $W_j=e^{s_j-m}$, still **unnormalized**. The denominator continues separately through [`update_row_sum`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3429-L3437). After the weight handoff, the MMA warp [calls `gemm_pv`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2570-L2592) with `O_should_accumulate` initially false.

### Can the next multiply skip the correction? {#kf-threshold}

Keys 0–127 bring the new peak 5. The [online update](#kf-online) would change the reference, rescale 128 old output components per query and then add the next product. But keeping 3 as the reference for **both** tiles is also valid. Then the weight at key 1 is $e^{5-3}=7.389056$. A weight can exceed one before the division.

The [BF16 setup](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2953-L2972) gives [`SoftmaxSm100.update_row_max`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/softmax.py#L378-L403) a threshold of eight in base-two units. Why base two? The implementation evaluates $e^x=2^{x\log_2 e}$. It combines the score scale and $\log_2 e$ into `scale_log2`. With raw maxima 24 and 40, the proposed increase is

$$
(40-24)\times(1/8)\times\log_2 e \approx 2.885.
$$

This fits within eight. Keep 24 as the raw reference and set `acc_scale` to one. The threshold is a policy for deciding when to pay for correction. It does not change the visibility rule. [Polynomial evaluation of exponentials](#ch09:fa4-b300) is a separate choice. For this causal BF16 configuration on SM103 the [tuning entry](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L387-L399) sets [`ex2_emu_freq`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L704-L735) to zero.

The optional [array reference](#src-reference-L35) checks the complete probability row and the gradients. It needs NumPy.

``` {.bash}
python3 kernels/fa4/reference.py
python3 kernels/fa4/reference.py --score 9
python3 kernels/fa4/reference.py --score 9 --width 256
```

Read the last update of each run. The CPU model keeps $m$ in scaled units and converts the **gap** to base two.

| Score at key 1 | Rule | Final $m$ | Last $\alpha$ | $\ell$ | $U_0$ | Output |
|---:|:---|---:|---:|---:|---:|---:|
| 5 | Always raise | 5 | 0.135335 | 1.203438 | 0.600444 | 0.498941 |
| 5 | Delay small rises | 3 | 1 | 8.892271 | 4.436716 | 0.498941 |
| 9 | Either, two tiles | 9 | 0.002479 | 1.003726 | 0.501840 | 0.499977 |
| 9 | Either, one tile | 9 | 0 | 1.003726 | 0.501840 | 0.499977 |

::: {.lab-source file="kernels/fa4/reference.py" lines="13-52" title="Match each number to the CPU loop, from the first key index through the log sum"}
:::

On the GPU the row’s correction factor travels through [`sScale`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3342-L3351). Each [correction warp votes](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3587-L3614) on whether any of its rows has a scale below one. If so, [`correction_rescale`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3860-L3908) updates the old output before the next addition.

[`O_should_accumulate` becomes true](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L2634-L2675). The final `gemm_pv` uses the corrected old numerator and adds the last tile’s contribution. At the end, softmax can finish counting the weights while that multiply is still running. The [correction loop waits for the last output](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3659-L3719), multiplies by the reciprocal of the row sum and [converts into shared memory](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3990-L4008). The [store warp](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L4116-L4129) sends the finished tile to global memory. The [log sum](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py#L3787-L3816) returns to natural units. Both versions give $L=5.185182$ for the original probe.

:::: {#kf-wait-test .checkpoint}
The log sum is right but the output is negative

Suppose the final denominator is 8.892271 and the output numerator is still −0.729329 for the default score. Which operation should have changed that numerator? Would inspecting only the saved log sum catch its absence?

::: solution
The numerator still describes the right tile. The left tile’s `gemm_pv` should bring it to 4.436716. Check the last multiply, its accumulation flag and the [completion signal](#ch08:commit) the reader waits for. The log sum depends on scores alone. It can pass even if the multiply by $V$ never finishes.
:::
::::

## Recover the gradients from a single log sum {#kf-gradients}

The driver sets `dout[0, 129, 0, 0] = 1`. Every other upstream derivative is zero. That asks how changing any input changes this one output. The [`backward` wrapper](#src-fa4-L61) requests gradients of `out` alone.

Recompute the masked score for key 128 and use $L$ to recover $p_{128}=e^{1-5.185182}\approx0.015219$.

What if we change the **key**? Its score changes, so the share of every value changes. For our one feature, write $O=A/B$ with $A=\sum_j e^{s_j}V_j$ and $B=\sum_j e^{s_j}$. Increasing $s_j$ changes $A$ at rate $e^{s_j}V_j$ and $B$ at rate $e^{s_j}$. Differentiating the quotient gives

$$
\frac{\partial O}{\partial s_j}
= \frac{e^{s_j}V_j}{B}-\frac{A}{B}\frac{e^{s_j}}{B}
= p_j(V_j-O).
$$

At key 128, $dS_{128}=0.015219(2-0.498941)\approx0.022845$. Since $cQ=8/8=1$, this also gives $dK_{128}$.

For a vector output, take the dot product with the incoming gradient $dO$. The [same derivation](#ch09:softmax-gradient) replaces $V_j$ by $dP_j=dO\cdot V_j$ and $O$ by $\delta=dO\cdot O$.

A second way to check the sign is to change just one key. Raise its score by $10^{-5}$, lower it by the same amount, and divide the difference in outputs by $2\times10^{-5}$.

``` {.bash title="Optional full-array checks with NumPy"}
python3 kernels/fa4/reference.py --check-arrays
```

::: {.lab-source file="kernels/fa4/reference.py" lines="154-176" title="Perturb one score at a time and compare the slopes with dK"}
:::

::: {.lab-source file="kernels/fa4/reference.py" lines="55-71" title="Accumulate the two contributions to dQ and write this query’s dK and dV by key"}
:::

## Read the three parts of the CuTe backward pass {#kf-backward}

Preprocessing computes $\delta_i=dO_i\cdot O_i$ from the saved output. The main kernel reconstructs probabilities from scores and log sums, then accumulates contributions to $dK$ and $dV$ across queries. In this configuration a CTA pair covers 256 keys. Contributions to $dQ$ from different key ranges must meet before the final cast.

A single nonzero output gradient can hide an overwrite. Add a second unit gradient at query 130. Its zero query vector gives equal weights to 131 visible keys, adding $1/131$ to each corresponding value gradient.

Return to [`FlashAttnFunc.backward`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L3768-L3833). Retrieve the saved tensors and take the ordinary `_flash_attn_bwd` branch.

### Prepare the row and clear the accumulator {#kf-preprocess}

The interface [calls `_bwd_preprocess`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L2674-L2689) before the large matrix operations. Find the [reduction of `O` times `dO`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_preprocess.py#L452-L465). Its result `dpsum` is our $\delta$. For a one-hot `dout`, it is just the saved feature 0. The same kernel [clears the FP32 query-gradient buffer and converts the log sum](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_preprocess.py#L503-L549) to base two.

### Let a pair of blocks own the keys {#kf-pair}

Backward reuses each key across queries. The default [backward configuration](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L3676-L3704) pairs [two CTAs](#ch08:cta-pair) for this [128-wide head](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/config.py#L3107-L3114).

Follow the [construction of `FlashAttentionBackwardSm100`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L2876-L2902), its [compilation](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L2907-L2942) and the [launch in `__call__`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L1452-L1547). In the device [`kernel`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L2091-L2284), warp 13 loads inputs, warp 12 handles matrix instructions, warps 4–11 run `compute_loop` and warps 0–3 reduce $dQ$.

The source [defines five products](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L3205-L3309). Read the names against the coordinates of the output.

| Call | Mathematical result including any final scale | Axis summed over |
|:---|:---|:---|
| `mma_qk_fn` | $S^\mathsf{T}=cKQ^\mathsf{T}$ before masking | Query and key features |
| `mma_dov_fn` | $dP^\mathsf{T}=V\,dO^\mathsf{T}$ | Output features |
| `mma_pdo_fn` | $dV=P^\mathsf{T}dO$ | Queries |
| `mma_dsq_fn` | $dK=c\,dS^\mathsf{T}Q$ | Queries |
| `mma_dsk_fn` | $dQ=c\,dS K$ | Keys |

### Run all five products on two adjacent queries {#kf-five-products}

A single upstream 1 can hide an overwrite of a key gradient. Add another at query 130.

Query 130 can see all 131 keys. With every score equal, each key contributes a fraction $1/131$ to its output.

::: {.lab-source file="kernels/fa4/reference.py" lines="178-202" title="Run the five backward products and check both queries"}
:::

The first two products produce shape `(131, 2)`. At `ST[130, 0]` the future key is forbidden.

### Overlap adjacent tiles without losing the last product {#kf-overlap}

The two-CTA branch for this width uses a [pipelined schedule](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L281-L297). In its [first iteration](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L3439-L3470), find the calls for scores, $dP$ and $dV$. Where did $P$ come from between those calls? The compute warps [reapply the mask and exponentiate the reconstructed scores](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L4482-L4558), then [subtract `dpsum` and multiply by the fraction](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L4617-L4641) to get $dS$.

To form $dQ$, the two 128-key halves must meet. The compute warps [send half a tile of score gradients to the peer](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L4734-L4753) through [distributed shared memory](#ch07:cluster). The [relay warp](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L2323-L2333) waits for the copy and signals the leader. Look for the [wait before `mma_dsk_fn`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L3506-L3526). Without that dependency, the multiply could read the previous tile’s data. After the loop the [last $dK$ and $dQ$ products](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L3535-L3554) still have to run.

### Add the partial results and return to PyTorch {#kf-reduction}

For this call, the [key and value stores](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L4787-L4825) apply the score scale to $dK$ alone. The [`dQacc_reduce` path](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_bwd_sm100.py#L5173-L5195) adds FP32 contributions into `dq_accum`. Back in [`interface.py`](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L2980-L2998), `_bwd_postprocess_convert` applies the scale once and converts the query gradient to its output type.

Check that result on the CPU. The right tile contributes **−0.060357** to $dQ$ and the left contributes **+0.036760**.

:::: {#kf-gradient-test .checkpoint}
Can a missing query hide in the key gradients?

In the two-query calculation $dV$ changed at every key but $dK$ stayed the same. A teammate suspects the second query was skipped in the $dK$ loop. Which one input could you change to test this?

::: solution
With $Q_{130}=0$, every key receives an extra $1/131$ in $dV$ and the extra $dK$ term vanishes because it contains $Q_{130}$. Set `Q[1, 0] = 0.125` and recompute both passes. Now key 130 has a finite positive probability and its value 9 exceeds the row average. Its $dK$ must be positive. The two assertions comparing against the zero-query case should now fail.
:::
::::

## Check the saved output before timing the call {#kf-checks}

The CPU check compares the tiled result with one sum over all 130 visible keys. It also checks the rounding point by changing only the weights used in the second product.

``` {.bash}
python3 kernels/fa4/check.py
```

On a Blackwell GPU, use the [FA4 setup](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/kernels/fa4#gpu-setup). The recorded runs used a B300 SXM6 PC, CUDA 13.0, PyTorch `2.11.0+cu130`, `nvidia-cutlass-dsl` 4.9.0 and `flash-attn-4` 4.0.0b44. The [driver](#src-fa4-L114) prints the device, package versions and import path.

``` {.bash}
python3 kernels/fa4/fa4.py --probe
python3 kernels/fa4/fa4.py --dense --seqlen 513
python3 kernels/fa4/fa4.py --bench
```

| Quantity | NumPy in FP64 | Recorded B300 probe |
|:---|---:|---:|
| Output feature 0 | 0.498941 | 0.498046875 |
| Log sum | 5.185182 | 5.185182571 |
| $dV$ at key 128 | 0.015219 | 0.015198 |
| $dK$ at key 128 | 0.022845 | 0.022827 |
| $dK$ at key 1 | 0.000880 | 0.001625 |
| $dK$ and $dV$ at key 130 | 0 | 0 |

At key 1, rounding the saved output changes the difference in $dS$ from 0.001059 to $0.5-0.498046875=0.001953125$. Holding the probability at 0.830953 predicts 0.001623, close to the observed 0.001625.

The shifted output is about 1.498941. Its distance from 1.5 is 0.001059, less than half the BF16 spacing, $2^{-8}=0.00390625$.

This prediction isolates the rounding of the saved scalar. To evaluate the actual implementation, [`reference`](#src-fa4-L31) starts from the same BF16 inputs, builds the full score matrix in FP32 and lets PyTorch differentiate it. [`check`](#src-fa4-L68) compares every element of $O,L,dQ,dK,dV$.

::: {.lab-source file="kernels/fa4/fa4.py" lines="31-46" title="Build the full FP32 reference from the original rounded inputs"}
:::

::: {.lab-source file="kernels/fa4/fa4.py" lines="68-81" title="Check shapes and compare all five tensors"}
:::

At 513 keys, a fifth tile contains just one key. Without causality, even query 0 uses it. Passing 512 but failing 513 suggests a length bug. Failure only on the marked future key suggests a diagonal mask bug. The [three recorded comparisons](#fa4-run) passed. The quadratic reference limits the driver to 4,096 tokens.

The final command restores causal attention with random BF16 inputs of shape `(1, 1024, 4, 128)`, seed 0 and scale $1/\sqrt{128}$. After ten warm-ups, [CUDA events](#ch11:measure) on the current stream bracket twenty calls at a time. The median of eleven such per-call samples was **61.98 µs forward** and **485.50 µs backward**. To explain them, inspect the [stream timeline](#ch11:tools) for the preprocessing, matrix work, reductions and conversion we just followed.

::: {.lab-source file="kernels/fa4/fa4.py" lines="84-101" title="Time one callable after warm-up with stream events"}
:::

::: {.lab-source file="kernels/fa4/fa4.py" lines="114-158" title="Read the driver from input construction to the two timed calls"}
:::

For output near 9, inspect the mask at key 130. For a correct log sum but negative output, check the last value product. A positive query gradient suggests a missing negative partial. If key 1’s gradient nearly doubles, inspect the saved output at full precision.
