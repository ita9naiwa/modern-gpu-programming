# RMSNorm {#kernel-rmsnorm}

::: chapterlead
In `fused_add_rmsnorm_cute`, a thread can save the residual sum $1+2=3$ as soon as it reads both inputs. Normalizing that 3 requires the sum of squares across the entire row.
:::

## Inside a decoder call to `fused_add_rmsnorm_cute` {#kr-row}

The decoder gets both matrices it needs from a single call to [the PyTorch operator](#src-fused-L270) in `kernels/rmsnorm/fused.py`.

``` {.python}
y, h, rstd = fused_add_rmsnorm_cute(x, r, w, 1e-6)
```

The kernel returns the residual sum `h`, row scale `rstd` and normalized output `y`. See [launch](#kr-entry), [fusion](#kr-fusion) and [backward](#kr-training).

### Why does the last feature change the first output? {#kr-feature}

Add the [residual](#ch14:why-this-kernel) to get `h = x + r`. Each of the $M$ rows has its own scale $s$. All rows share the same $D$ weights.

Add `[2, 0, 0, 0, 0]` to `[1, 0, 0, 0, 0]` and to `[1, 0, 0, 0, 4]`. Both rows save 3 in column 0.

$$
s=\left(\frac{1}{D}\sum_{j=0}^{D-1}h_j^2+\epsilon\right)^{-1/2},
\qquad y_j=h_j\,s\,w_j.
$$

With unit weights and $\epsilon=10^{-6}$, the 4 raises the sum of squares from 9 to 25. The first output drops from 2.23607 to 1.34164 before rounding. A thread can store the 3 immediately, but it needs the row reduction to normalize it.

Changing the 4 to 40 must leave token 0 at 2.23607. A global mean leaks information before the [causal mask](#one-head) and gives about 0.236.

## From PyTorch buffers to a CuTe launch {#kr-entry}

The [B300 call](#src-fused-L270) takes contiguous BF16 inputs on one device.

The [launcher](#src-fused-L245) specializes on the tile count. With 256 threads and eight values per thread, column 2,056 starts thread 1’s second pack. A width of 5,000 needs a third trip.

For the [B300](#ch13:why-install) timing width of **4,096**, place 3 and 4 in columns 0 and 2,056. The scale $1/\sqrt{25/4096+10^{-6}}\approx12.79895$ gives 38.39685 and 51.19581, which round to 38.5 and 51.25 in BF16.

``` {.python title="Check both outputs of the fused operator on the GPU"}
import torch
from kernels.rmsnorm.fused import fused_add_rmsnorm_cute

x = torch.zeros((1, 4096), device="cuda", dtype=torch.bfloat16)
r = torch.zeros_like(x)
w = torch.ones(4096, device=x.device, dtype=x.dtype)
x[0, 0], r[0, 0], x[0, 2056] = 1, 2, 4
y, h, rstd = fused_add_rmsnorm_cute(x, r, w, 1e-6)
assert torch.equal(h, x + r)
assert y[0, [0, 2056]].tolist() == [38.5, 51.25]
assert abs(rstd.item() - 12.79895) < 1e-4
```

The [custom operator](#ch10:custom-op) starts by checking shapes, contiguity, devices and types.

| Caller | Shape | CuTe argument | Job |
|:---|:---|:---|:---|
| `x`, `r` | Each $(M,D)$ | `mX`, `mR` | Update and previous residual |
| `w` | $(D,)$ viewed as $(1,D)$ | `mW` | One row of learned weights used for every token |
| `y`, `h` | Each $(M,D)$ | `mY`, `mH` | Fresh BF16 output buffers |
| `rstd` | $(M,)$ | `mRstd` | One FP32 scale per token |

A `w` of length 4,096 becomes a view of shape `(1, 4096)` so the kernel can take a slice of row 0 for **every** output row. The [DLPack conversion](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_runtime.html) exposes the tensor storage to CuTe. `assumed_align=16` promises 16-byte alignment. It cannot repair a [misaligned slice](#ch02:the-alignment-contract-and-the-tail).

### What gets compiled and what gets reused? {#kr-compile}

[`_get_1pass_compiled`](#src-fused-L245) uses [256 threads with eight BF16 values each](#src-fused-L21), or 16 bytes per thread and 2,048 columns per tile. Thus `num_tiles = (D + 2047) // 2048` gives two trips at width 4,096 and three at 5,000. Column $2056=2048+8$ starts **thread 1’s second pack**.

On the first call for `(M, D, num_tiles, x.dtype)`, `cute.compile` prepares [`_fused_add_rmsnorm_1pass_jit`](#src-fused-L139). The launcher groups the 256 threads into a **block**, whose members can cooperate on a row. It specifies who copies which values and schedules one block per row on the current [CUDA stream](#ch13-pytorch-streams-and-pointers).

The [call to `fn`](#src-fused-L282) omits `num_tiles` because `NUM_TILES` is a [compile-time constant](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_jit_caching.html). The compiler can unroll loops and size private storage.

::: {.lab-source file="kernels/rmsnorm/fused.py" lines="245-303" title="Trace the compile key, the six tensor views and the three returned buffers"}
:::

During tracing, [`register_fake`](#src-fused-L297) supplies [output shapes and dtypes](https://docs.pytorch.org/tutorials/advanced/python_custom_ops_functional.html). [`_fused_add_rmsnorm_1pass_kernel`](#src-fused-L31) computes the values.

The first four kernels in `kernels/rmsnorm/rmsnorm.py` take a ready-made row `x`. The [`fused` branch](#src-rmsnorm-L216) adds the residual and returns to the launcher above. Run the Python traces from the directory containing `kernels/`.

## One thread can do it all, given two passes {#kr-thread}

The [naive kernel](#src-rmsnorm-L26) accumulates squares in FP32. Once the scale is ready it must reload each original value. The square of 3 cannot tell us whether the input was 3 or −3. With one thread per row, consecutive lanes also start a full row apart.

``` {.bash}
python3 kernels/rmsnorm/trace.py --stage naive
```

``` {.text}
Input: [3, 0, 0, 0, 4]  (all weights = 1)
Sum of squares = 25
Mean square    = 25 / 5 = 5
Scale          = 1 / sqrt(5 + 1e-06) = 0.44721355
y[0] = 3 * scale = 1.34164065  (BF16: 1.34375)
```

Between 1 and 2, BF16 spacing is $1/128$. Since $1.34164065 × 128\approx171.73$, the nearest value is $172/128=1.34375$. The squares and their sum are exact in both GPU FP32 and Python floats. The trace models final [rounding](#ch11:ulp-measuring-error-as-a-distance-in).

``` {.python}
total = total + v * v
scale = cute.math.rsqrt(total / cutlass.Float32(D) + eps)
y[row, col] = cutlass.BFloat16(v * scale * weight)
```

At `rsqrt`, `v` holds 4. The squared sum cannot distinguish 3 from −3, so the [`naive` kernel](#src-rmsnorm-L26) rereads the input.

::: {.lab-source file="kernels/rmsnorm/rmsnorm.py" lines="26-47" title="Read the row twice in naive"}
:::

The [kernel launch](#ch01:jit-launch) in the [`naive` branch](#src-rmsnorm-L177) assigns row `256 * block + tid` to each thread. At 256 threads per block, 4,096 rows need only 16 blocks. Within each block, threads form [warps of 32](#ch01:sm-warp-simt), with **lane** indices 0–31.

With 4,096 contiguous BF16 values per row, lane 0 begins at byte 0, lane 1 at byte 8,192 and lane 2 at byte 16,384. Each needs two bytes. In the [32-byte sector model](#ch02:transactions) the first load in that warp touches 32 distinct sectors.

## One warp shares a row {#kr-warp}

Assign a warp to each row. Lane $l$ reads $l+32t$ and reduces its subtotal with the other lanes. At width 33, columns 0 and 32 now belong to the same lane. This test could pass even with a broken shuffle. Move the 4 to column 31 to exercise the exchange.

The [launch for `warp`](#src-rmsnorm-L180) gives each row a block containing exactly 32 threads. Lane $l$ visits columns $l, l+32, l+64,\ldots$ until it reaches the width. This [thread–value layout](#ch05:tv) describes who visits each column.

``` {.bash}
python3 kernels/rmsnorm/trace.py --stage warp --width 33 --other 31
python3 kernels/rmsnorm/trace.py --stage warp --width 33 --other 32
```

| Column of the 4 | Lane 0’s squares | Lane 31’s squares | Sum across the warp |
|---:|:---|:---|---:|
| 31 | $9+0$ | $16$ | 25 |
| 32 | $9+16$ | $0$ | 25 |

Each lane first adds its own squares in `local`. Then `cute.arch.warp_reduction_sum(local)` combines the 32 numbers and returns their sum to every lane. A [warp reduction](#ch02:shuffle) lets lanes exchange partial sums while the original columns stay in place.

::: {.lab-source file="kernels/rmsnorm/rmsnorm.py" lines="50-73" title="Follow col from the first stripe to the second in warp"}
:::

Both runs give $3/\sqrt{25/33+10^{-6}}=3.446735\ldots$, rounded to 3.453125 in BF16. Why did the answer grow from 1.34375? Extending the token with 28 real zeros reduced its mean square.

## Eight warps meet in eight shared slots {#kr-block}

At width 4,096, moving from 32 to 256 threads cuts each lane’s work from 128 to 16 columns per pass. Now eight warp sums must meet.

Return to width 33 with the 4 in column 32. It now belongs to thread 32, lane 0 of warp 1.

Warp 0 alone gives $3/\sqrt{9/33+10^{-6}}\approx5.745$. Including warp 1’s 16 gives 3.447.

Eight FP32 slots in [shared memory](#ch01:memory-hierarchy) carry the subtotals across warps.

``` {.text}
                  warp 0              warp 1             warps 2–7
first sum           9                   16                   0
writer           thread 0             thread 32          64, 96, ...
                   ↓                    ↓                    ↓
shared slots      [9,                  16,              0, 0, ...]
                  ───────────── first block barrier ─────────────
reader           thread 0             thread 1          threads 2–7
                  └───────────── all in warp 0 ──────────────────┘
second sum       25   →   thread 0 writes the scale into slot 0
                  ───────────── second block barrier ────────────
                 all 256 threads can now use the scale
```

In [`block_scale`](#src-rmsnorm-L76) the write uses the **warp number**. The read uses the **lane number** inside warp 0. Its lanes 8–31 supply zero. The first [block barrier](#ch02:implementation-where-the-warp-ends-a) lets the readers rely on all eight stores. The second prevents another warp from mistaking the old 9 for the new scale. Thread 255 has no input here, yet it must still reach both barriers.

::: {.lab-source file="kernels/rmsnorm/rmsnorm.py" lines="76-116" title="Trace the two uses of slots[0] through block_scale and block"}
:::

:::: {#kr-warp-test .checkpoint}
Which test lets a broken kernel pass?

Keep the 3 at column 0. Move the 4 between columns 31 and 32. A programmer replaces the second reduction with the subtotal of warp 0. Which placement hides the mistake? Predict the first output in the other case before rounding.

::: solution
Column 31 leaves 25 in slot 0, enough to get the scale right by accident. Column 32 leaves only 9. Dividing 9 by 33 gives too small a mean square, so the reciprocal grows and the first output rises to about 5.745. Check both slots with `python3 kernels/rmsnorm/trace.py --stage block --width 33`.
:::
::::

The [block launch](#src-rmsnorm-L183) still reads each input twice. Caching 16 values per thread can eliminate the second read.

## Keep two packs of eight values per thread {#kr-vector}

The [vector kernel](#src-rmsnorm-L119) maps pack position $j$ to column $2048t+8\,\mathrm{tid}+j$. At width 4,096 each thread saves two packs. They need distinct storage until the reduction finishes.

At width 2,051, only thread 0’s first three positions are valid on trip 1. Keep the physical pitch at 2,056 BF16 elements for alignment and divide by 2,051. Check that input padding cannot affect the scale and output padding is untouched.

The [`vector` kernel](#src-rmsnorm-L119) requests [128-bit copies](#ch02:vector) on complete packs. That is a choice made by the kernel author.

``` {.python}
atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16,
                           num_bits_per_copy=128)
threads = cute.make_layout((1, THREADS), stride=(THREADS, 1))
values = cute.make_layout((1, VEC), stride=(VEC, 1))
part = cute.make_tiled_copy_tv(atom, threads, values).get_slice(tid)
```

The **atom** specifies the copy size and data type. Each [layout](#ch05:make-layout) places a single row along the column direction. The first numbers the threads 0–255, the second numbers a thread’s eight positions 0–7. Combining them puts eight neighbors in each thread, then moves to the next thread. `get_slice(tid)` selects one thread’s part of this plan. Unpack the column arithmetic before opening the rest of the kernel.

$$
\text{column} = 2048\,t + 8\,\text{tid} + j.
$$

``` {.python}
src = part.partition_S(cute.local_tile(x, (1, TILE), (row, t)))
frag = cute.make_fragment_like(src)
```

[`local_tile`](#ch05:thread37) selects the whole tile. `partition_S` selects this thread’s eight source positions within it. Both operations describe views. The data moves into thread-local storage at `cute.copy(atom, src, frag)`. Each tile can reuse `frag` once the thread has put its inputs in `saved[t, j]` and accumulated their squares. The extra tile index keeps the first eight values safe when the next eight arrive.

### What if a pack runs off the end? {#kr-tail}

At width **2,051**, put 3 and 4 at opposite ends and zero the rest. The last tile has three valid entries. To keep row starts 16-byte aligned, the driver rounds the [pitch](#ch02:a-misaligned-start-even-a-contiguous) up to $257\times8=2056$ BF16 values.

The five padding positions contain `NaN` on input and `-99` on output. On trip 1, thread 0 starts at `base = 2048`. Its test for a wide copy fails because $2048+8>2051$. The `vector` kernel now checks `base + j < D` **before each scalar read**.

| Position `j` | Column | Input storage | Thread 0’s `saved[1, j]` | Output action |
|:---|:---|:---|:---|:---|
| 0–1 | 2,048–2,049 | 0 | 0 | Store zeros |
| 2 | 2,050 | 4 | 4 | Store the scaled, weighted 4 |
| 3–7 | 2,051–2,055 | `NaN` | 0 | Leave `-99` untouched |

Thread 0 still has the 3 from trip 0. Its two packs contribute $3^2+4^2=25$, the entire sum of squares.

The output tolerance in the GPU check allows a difference of about $0.008\times27.125=0.217$ here. The incorrect value would pass. The FP32 scale, however, shifts by about 0.12%, far beyond its 0.005% tolerance. That is a reason to check the scale separately. Compare the [CPU trace](#rmsnorm-vector) with `python3 kernels/rmsnorm/trace.py --stage vector --width 2051`.

::: {.lab-source file="kernels/rmsnorm/rmsnorm.py" lines="119-169" title="Find the wide and guarded copies on both sides of block_scale"}
:::

:::: {#kr-pack-test .checkpoint}
Can the sum be right while the first output is wrong?

A programmer uses just `saved[j]` for both trips. The 3 sits in column 0 and the 4 in column 2,050. The running total includes each value as soon as it arrives. Predict the sum, the saved first value and the first output.

::: solution
The sum is 25. On the second trip column 2,048 overwrites the 3 with zero at position 0. Applying a correct scale to zero produces zero. Keep `saved[t, j]` so that trip 1 can write its own position 0.
:::
::::

### Did the compiler really keep the 3? {#kr-registers}

At width 4,096 thread 0 needs its two packs at relative byte offsets 0 and $2048\times2=4096$, written `0x1000` in hexadecimal. Predict two wide input loads before the scale, two wide weight loads and two wide output stores.

In the [recorded B300 disassembly](#rmsnorm-sass), the first pack arrives in registers `R8` through `R11`. The 3 is widened into `R0` and squared. After both barriers the multiply uses that same `R0` and the scale in `R16`. The later load supplies the weight. This evidence comes from the machine instructions, called [SASS](#ch03:sass), for one build.

## Fuse the residual addition without changing the row {#kr-fusion}

In [`split`](#src-rmsnorm-L226), `torch.add(x, r, out=h)` writes the sum before `vector` reads it on the same [CUDA stream](#ch13-pytorch-streams-and-pointers). Fusion saves the read.

Follow the [`fused` branch of `prepare`](#src-rmsnorm-L216) back into [the launcher in `fused.py`](#src-fused-L153). The driver binds the six tensor views to a compiled function directly.

### Where does the 4 go on the second trip? {#kr-loops}

At [width 4,096](#kr-entry), the [kernel setup](#src-fused-L43) assigns eight neighbors per trip with `tiled_copy.get_slice(tid)`. The launcher leaves `num_bits_per_copy` unspecified.

In [the first loop](#src-fused-L68), thread 0 loads columns 0–7. Position 0 holds 1 in `rX` and 2 in `rR`.

``` {.python}
hq = cutlass.BFloat16(cutlass.Float32(rX[j]) + cutlass.Float32(rR[j]))
rH_tmp[j] = hq
rH_cache[t, j] = hq
hf = cutlass.Float32(hq)
local_sq = local_sq + hf * hf
```

| Where the 3 goes | What uses it | When its storage can change |
|:---|:---|:---|
| `rH_tmp[j]` | A store to the caller’s `h` | After the current pack is stored |
| `rH_cache[t, j]` | A multiply by the final scale and weight | After this trip’s output is computed |
| `local_sq` as a contribution of 9 | The warp sum, then the row sum | Once the reduction has consumed it |

| Thread | `rH_cache[0, 0]` | `rH_cache[1, 0]` | Final `local_sq` |
|:---|---:|---:|---:|
| 0 | 3 | 0 | $3^2+0^2=9$ |
| 1 | 0 | 4 | $0^2+4^2=16$ |
| 2–255 | 0 | 0 | 0 |

Between the [two barriers](#src-fused-L101), warp 0 combines 25 with seven zeros.

In [the second loop](#src-fused-L116), `tWgW` always reads weight row 0. The destination `tYgY` follows the token row. With unit weights the BF16 stores reproduce [38.5 and 51.25](#kr-entry).

The two loops make one pass over `x` and `r`. Only the weights need loading in the second loop.

At width 2,051, trip 1 fails the block-wide test `(t + 1) * TILE_COLS <= D`. The [tail path](#src-fused-L85) partitions an [identity tensor](#ch02:identity-tensor-predication) like the data to check coordinates before loading. Only positions 0–2 of thread 0’s `pred` are true. The flags guard both inputs, addition, the store to `h` and, in the [output tail](#src-fused-L127), weights and normalized stores.

::: {.lab-source file="kernels/rmsnorm/fused.py" lines="30-160" title="Follow hq into both outputs in the fused kernel and its launcher"}
:::

### Why round before squaring? {#kr-rounding}

To test [when BF16 rounding occurs](#ch14:the-math), replace the exact sum $1+2$ with $1+1/256$. Both inputs are representable, but their sum lies halfway between 1 and $1+1/128$. Ties-to-even rounds it to 1 before normalization in the split kernel.

| Value used for $a$ | Scale $s$ | $128\,a\,s$ | Stored first output |
|:---|---:|---:|---:|
| Rounded sum $1$ | 1.58113685 | 202.386 | $202/128=1.578125$ |
| Raw sum $1+1/256$ | 1.57805173 | 202.780 | $203/128=1.5859375$ |

Both kernels must produce **1.578125**. Keeping a little extra precision for the normalization would silently feed the next layer a different row from the one saved for the skip connection.

``` {.bash}
python3 kernels/rmsnorm/trace.py --stage split
python3 kernels/rmsnorm/trace.py --stage fused
```

### What does a training step save? {#kr-training}

To ask PyTorch for gradients, the driver calls [the training wrapper](#src-fused-L306) with `FusedAddRMSNormCute.apply(x, r, w, eps)`. Its forward method calls the same operator as before, returns `y, h` and saves `h, rstd, w`.

With unit weights and loss `y[0]`, increasing the 4 reduces the scale, so its gradient is **negative**. Let `gy` and `gh` be the incoming gradients. [`backward`](#src-fused-L315) calls $a_j=gy_j\,w_j$ `gw_` and the weight gradient `dw`.

Each $h_j$ affects its own output directly and all outputs through $\partial s/\partial h_j=-h_j s^3/D$. The shared term uses one reduction, `dot`. At the saved values the smooth derivative is

$$
\mathrm{dot}=\sum_i a_i h_i,
\qquad
dh_j = s\,a_j - \frac{s^3}{D}\,h_j\,\mathrm{dot} + gh_j .
$$

``` {.python example="kr_backward"}
from math import isclose, sqrt

def loss(last, direct):
    return 3 / sqrt((9 + last**2) / 5 + 1e-6) + direct * last

s = 1 / sqrt(5 + 1e-6)
delta = 1e-5
for direct in (0, 1):
    observed = (loss(4 + delta, direct) - loss(4 - delta, direct)) / (2 * delta)
    assert isclose(observed, -3 * 4 * s**3 / 5 + direct, abs_tol=1e-9)
    print("Direct gradient", direct, "total at column 4", round(observed, 5))
```

Expect −0.21466 and +0.78534. A perturbation this small could disappear in a BF16 conversion. The wrapper propagates the gradient through the cast and uses FP32 arithmetic for the [backward rule](#ch10:rmsnorm-backward).

::: {.lab-source file="kernels/rmsnorm/fused.py" lines="306-325" title="Find the dot product and the direct residual gradient in backward"}
:::

There are [two separate tests](#src-fused-L443) in `fused.py`. The first puts the custom operator in a compiled forward function. The second supplies **both** `gy` and `gh` to the training wrapper and compares `dx`, `dr` and `dw` individually with an FP64 autograd calculation.

## Design a row that keeps exposing the bug {#kr-audit}

To force a cross-warp reduction with eight values per thread, put 3 in column 257 and 4 in column 32. Their owners are threads 32 and 4. The first two warp sums should be 16 and 9. A different assignment can produce the same final answer with both values in one warp. Inspect subtotals as well as the final BF16 value.

| Assignment | Who owns column 32? | Can the owner of column 0 see both squares in its warp? |
|:---|:---|:---|
| One warp, scalar | Lane 0 on trip 1 | Yes |
| Eight warps, scalar | Thread 32, warp 1 | No |
| Eight warps, packs of eight | Thread 4, warp 0 | Yes |

To find a new warp boundary, [invert the layout](#ch14:cute-dsl). Divide the column by 2,048 for the tile, the remainder by eight for the thread, then the thread by 32 for the warp.

:::: {#kr-distance-test .checkpoint}
Can moving the 4 farther away make a bad reduction look correct?

Put the 4 at column 32 and then at 2,305. In which run would the warp holding the 3 have enough information to compute its output alone?

::: solution
Column 32 belongs to thread 4 in warp 0. Thread 32 in warp 1 needs the block reduction to receive that 16. But $2305=2048+257$ places the 4 in the **same thread** as the 3, one trip later. Even a private subtotal suffices for this particular output.
:::
::::

``` {.bash}
python3 kernels/rmsnorm/trace.py --stage vector --width 4096 --first 257 --other 32
python3 kernels/rmsnorm/trace.py --stage vector --width 4096 --first 257 --other 2305
```

Look for `[16, 9, ...]` and then `[0, 25, ...]`. Both give 38.5 for the stored output. To stress several [assignments](#rmsnorm-audit) with one test, include a third design where each thread takes 16 consecutive columns.

| Assignment | Thread holding 3 at 257 | Thread holding 4 at 544 | Warp pair |
|:---|---:|---:|:---|
| Scalar, step of 256 | 1 | 32 | 0 and 1 |
| Sixteen consecutive values | 16 | 34 | 0 and 1 |
| Packs of eight across two tiles | 32 | 68 | 1 and 2 |

``` {.bash}
python3 kernels/rmsnorm/check.py
```

The [interleaved kernel](#src-interleaved-L38) implements the first assignment for rows of exactly 4,096 features. Each thread keeps 16 sums in registers.

Change only the first loop to `c = t * 16 + k`. Now thread 16 reads column 257 on its second visit, but it still writes that value to column $256 + 16 = 272$. The row total can be right while an individual output goes to the wrong column. The [driver](#src-interleaved-L129) checks the saved sum and the normalized output separately.

``` {.bash title="Run the fixed-width kernel on a B300"}
python3 kernels/rmsnorm/interleaved.py
```

## Check six implementations and compare their times {#kr-timing}

The [GPU driver](#src-rmsnorm-L234) tests four kernels on a ready-made row and two that also produce it. In both cases the first row ends up with 3 and 4 at opposite ends. After [GPU setup](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/kernels/rmsnorm#gpu-setup), check the tail before timing.

``` {.bash}
python3 kernels/rmsnorm/rmsnorm.py --shape 7 2051 --check-only
python3 kernels/rmsnorm/rmsnorm.py
```

Seven rows cover the hand calculation, an all-zero row and five random rows, leaving most `naive` threads idle. At width 2,051, input padding contains `NaN` and output padding must retain `-99`.

In [`rmsnorm.py`](#src-rmsnorm-L191) the reference rounds the residual sum first and accumulates in FP64. This differs from the [smooth FP64 reference](#src-fused-L331) used by `fused.py`, which adds in double precision and can already differ from the stored sum before normalization. The six-stage driver requires the returned `h` to agree exactly. It allows [small errors](#ch11:numerics) in `y` and the scale because changing the order of FP32 additions can change their rounding. Open [`prepare`](#src-rmsnorm-L200) to see which function is compiled and which tensors it receives, then [`experiment`](#src-rmsnorm-L234) to find the checks that run before the timer starts.

::: {.lab-source file="kernels/rmsnorm/rmsnorm.py" lines="172-231" title="Match the launch shape, reference and input buffer to each stage"}
:::

::: {.lab-source file="kernels/rmsnorm/rmsnorm.py" lines="234-275" title="Check the result, scale, returned residual and untouched padding"}
:::

The default run times $4096\times4096$ BF16 matrices. Here are the recorded [plain](#rmsnorm-measure) and [residual](#rmsnorm-fused) results from one B300 SXM6 PC with PyTorch 2.11.0+cu130 and CuTe DSL 4.9.0. After three warm-ups, [CUDA events](#ch11:measure) timed seven batches of five calls with reused buffers. Each entry is the median of the seven per-call means. The timed region excludes compilation, allocation and reference checks.

| Task | Kernel | What changed | Median µs |
|:---|:---|:---|---:|
| Normalize | `naive` | One thread reads a row twice | 2,536.448 |
| Normalize | `warp` | One warp reads adjacent columns | 36.909 |
| Normalize | `block` | Eight warps split a row | 22.944 |
| Normalize | `vector` | Each thread saves two packs | 12.506 |
| Add and normalize | `split` | Write the sum, then read it with `vector` | 30.586 |
| Add and normalize | `fused` | Keep a private copy of each rounded sum | 28.870 |

The change from `block` to `vector` produced a factor of $22.944/12.506\approx1.83$. Several things changed together. To measure the contribution of keeping inputs, start from `vector`, keep its column mapping and reload the same packs after the reduction. Verify the extra loads in SASS before comparing the times.

Each $4096^2\times2$-byte matrix occupies 32 MiB. Both kernels read `x` and `r` and write `h` and `y`. Removing the extra read of `h` cuts logical traffic 20%, from 160 to 128 MiB excluding weights and scales. Median time fell only 1.716 µs (5.6%). Check [DRAM traffic](#ch11:ncu) for cache reuse and [register use](#ch01:occupancy-b300) for the cost of keeping sums live.

The [six-stage driver](#src-rmsnorm-L285) stops at $D=8192$. At 32,768 columns, 16 trips would leave 128 BF16 values live per thread. The [two-pass variant](#src-fused-L167) in `fused.py` writes `h` while accumulating squares and rereads it after the barriers.

The 3 had to survive until the 4 could affect it. We began by reading the 3 twice. We ended with a copy held by one thread, a single subtotal from each warp and one scale shared by the row. The caller still receives the 3 in `h`. Its normalized copy in `y` is now ready for the projection.
