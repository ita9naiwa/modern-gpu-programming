# RMSNorm {#kernel-rmsnorm}

::: chapterlead
In `fused_add_rmsnorm_cute`, a thread can save the residual sum $1+2=3$ as soon as it reads both inputs. A 4 thousands of columns away still affects how the kernel normalizes that 3.
:::

## Inside a decoder call to `fused_add_rmsnorm_cute` {#kr-row}

The decoder gets both matrices it needs from a single call to [the PyTorch operator](#src-fused-L270) in `kernels/rmsnorm/fused.py`.

``` {.python}
y, h, rstd = fused_add_rmsnorm_cute(x, r, w, 1e-6)
```

The kernel forms the residual sum `h`, then computes a reciprocal RMS `rstd` for each row. Applying that scale and the feature weights gives `y`. Saving the scale avoids recomputing it during the backward pass. We will follow this call into [the launcher](#kr-entry), work out how threads cooperate, then read [the two loops of the fused kernel](#kr-fusion) and [its backward rule](#kr-training).

### Why does the last feature change the first output? {#kr-feature}

Each row holds the features of one token. `x` is the update from a layer and `r` is the state carried around that layer, called the [residual](#ch14:why-this-kernel). Let $M$ count the rows and $D$ the features per row.

Take two tokens with five features each. Both start with the same residual `[2, 0, 0, 0, 0]`. The update adds 1 to the first feature of both tokens and 4 to the last feature of token 1 only. Both tokens save $1+2=3$ in column 0 of `h`.

**What should we multiply the 3 by?** Suppose we want the average squared feature to be one. Multiplying every feature in a row by $s$ multiplies that average by $s^2$. The second row has average square $(3^2+4^2)/5=5$, so we need $s^2\times5=1$. The positive solution is $1/\sqrt{5}$. This is the reciprocal of the **root mean square**, hence RMS normalization.

The actual layer adds a small $\epsilon$ inside the square root and learns one weight $w_j$ per feature, shared by all tokens.

$$
s=\left(\frac{1}{D}\sum_{j=0}^{D-1}h_j^2+\epsilon\right)^{-1/2},
\qquad y_j=h_j\,s\,w_j.
$$

Set every weight to one and $\epsilon=10^{-6}$. Work out the first output of each row before rounding.

- **Token 0** saves `[3, 0, 0, 0, 0]`. The five squares sum to $3^2=9$. Divide by five to get $1.8$, so $y_0=3/\sqrt{1.8+10^{-6}}\approx 2.23607$.
- **Token 1** saves `[3, 0, 0, 0, 4]`. The last feature adds $4^2=16$ to the sum. Now $9+16=25$, the mean square is $25/5=5$ and $y_0=3/\sqrt{5+10^{-6}}\approx 1.34164$.

The 4 changes the scale for **every** feature of token 1. Doubling `w[0]` would double the first output of **both** tokens and leave all other columns alone. An all-zero row gets scale 1,000 and returns zeros. The small addition inside the square root nudges the average square of a normalized nonzero row below one before the weights are applied.

**How can we catch a scale shared across tokens?** Change the 4 to 40. Token 1’s sum of squares jumps to $9+1600=1609$. Token 0 still has a sum of 9 and its first output must stay at 2.23607. A kernel that averages over all ten entries would use $(9+1609)/10=161.8$ for both tokens, driving the first output of token 0 down to about 0.236. A one-row test would miss this bug. Even a perfect [causal mask](#one-head) later in the decoder could never undo the influence of token 1 on token 0 here.

## From PyTorch buffers to a CuTe launch {#kr-entry}

Try one decoder row with **4,096** features, the width we will use for timing. Keep the 3 at the start and move the 4 to column 2,056. The scale becomes $1/\sqrt{25/4096+10^{-6}}\approx12.79895$. The two nonzero outputs should be 38.39685 and 51.19581 before rounding. Here is the complete call for a configured [B300](#ch13:why-install). You can follow the arithmetic on a CPU without running this block.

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

The [custom operator](#ch10:custom-op) starts by checking shapes, contiguity, devices and types. Use contiguous BF16 tensors on the same CUDA device. The wrapper checks that dtypes agree. The kernel itself uses BF16 for the cached sum. The use of `mutates_args=()` means the operation leaves its input tensors untouched. Follow each allocation into the kernel.

| Caller | Shape | CuTe argument | Job |
|:---|:---|:---|:---|
| `x`, `r` | Each $(M,D)$ | `mX`, `mR` | Update and previous residual |
| `w` | $(D,)$ viewed as $(1,D)$ | `mW` | One row of learned weights used for every token |
| `y`, `h` | Each $(M,D)$ | `mY`, `mH` | Fresh BF16 output buffers |
| `rstd` | $(M,)$ | `mRstd` | One FP32 scale per token |

A `w` of length 4,096 becomes a view of shape `(1, 4096)` so the kernel can take a slice of row 0 for **every** output row. The [DLPack conversion](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_runtime.html) exposes the tensor storage to CuTe. `assumed_align=16` promises 16-byte alignment. It cannot repair a [misaligned slice](#ch02:the-alignment-contract-and-the-tail). The example allocates fresh tensors and each matrix row occupies 8,192 bytes, a multiple of 16. For tricky widths use the padded driver below.

### What gets compiled and what gets reused? {#kr-compile}

The arithmetic in [`_get_1pass_compiled`](#src-fused-L245) tells us how much input each thread must retain. The [constants](#src-fused-L21) choose 256 threads and eight values per thread. A thread is one worker running the kernel. Eight BF16 values occupy 16 bytes, the size of the vector we will try to copy in a single instruction. A tile is the piece of a row they can cover in one trip, or 2,048 features. Thus `num_tiles = (D + 2047) // 2048` gives two for our row and three for width 5,000. The 4 at column $2056=2048+8$ is deliberately the first value of **thread 1’s pack on the second trip**.

On the first call for `(M, D, num_tiles, x.dtype)`, `cute.compile` prepares [`_fused_add_rmsnorm_1pass_jit`](#src-fused-L139). The launcher groups the 256 threads into a **block**, whose members can cooperate on a row. It specifies who copies which values and schedules one block per row on the current [CUDA stream](#ch13-pytorch-streams-and-pointers). A stream orders GPU work. Here `grid=(1, 1, 1)` launches one block. A batch of 4,096 rows launches 4,096 independent blocks.

Why does the [call to `fn`](#src-fused-L282) pass `M, D, eps, cur_stream` but omit `num_tiles`? The launcher declares `NUM_TILES` a [compile-time constant](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_jit_caching.html). The compiler can expand the tile loops and size the private storage in advance. The driver’s dictionary caches the resulting callable. A second call with the same key supplies current buffers and a stream to the cached code. Its inputs may contain completely different tokens.

::: {.lab-source file="kernels/rmsnorm/fused.py" lines="245-303" title="Trace the compile key, the six tensor views and the three returned buffers"}
:::

The [`register_fake` function](#src-fused-L297) has a separate job. When PyTorch traces a graph it can infer the shapes and dtypes of the three outputs from [this metadata implementation](https://docs.pytorch.org/tutorials/advanced/python_custom_ops_functional.html). No row has been normalized by that step. The numerical work starts in [`_fused_add_rmsnorm_1pass_kernel`](#src-fused-L31).

**Why open a second file?** The final kernel must solve four problems at once. Share a row, keep the sum alive, handle a short last tile and preserve the rounding of the residual addition. `kernels/rmsnorm/rmsnorm.py` isolates each decision with a working implementation. Its first four kernels call the ready-made row `x`. After we see how they keep the 3 alive, the [`fused` branch](#src-rmsnorm-L216) returns to exactly the CuTe launcher above. Run the CPU traces from the repository root or the folder containing `kernels/` after unzipping. They use ordinary Python.

## One thread can do it all, given two passes {#kr-thread}

Follow `[3, 0, 0, 0, 4]` with all weights one. If a thread tried to write the first result as soon as it read 3, it would have to guess which of the two rows above it was processing. Instead, the `naive` kernel finishes the sum first. Here is the CPU trace of its arithmetic.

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

**Why are there two answers?** The output uses BF16, a 16-bit floating-point format. Between 1 and 2 its representable values are spaced $1/128$ apart. Multiplying 1.34164065 by 128 gives 171.73 to two decimal places. The nearest grid point is $172/128=1.34375$. The GPU accumulates squares in FP32. The trace uses Python floats and models the final [rounding](#ch11:ulp-measuring-error-as-a-distance-in). For this row all the squares and their sum are exact in both.

Find these three lines in the kernel. The first lies in a loop over the row, the second between loops and the third in a second loop over the same row.

``` {.python}
total = total + v * v
scale = cute.math.rsqrt(total / cutlass.Float32(D) + eps)
y[row, col] = cutlass.BFloat16(v * scale * weight)
```

By the time `rsqrt` computes the reciprocal square root, `v` holds the 4. What happened to the 3? Its square contributed to `total`, which cannot tell us whether the original value was 3 or −3. The second loop reads the 3 again. The [`naive` kernel](#src-rmsnorm-L26) stores the FP32 scale separately in `inv[row]` so the caller can check it or reuse it.

::: {.lab-source file="kernels/rmsnorm/rmsnorm.py" lines="26-47" title="Read the row twice in naive"}
:::

**What does a neighboring thread read?** A [kernel launch](#ch01:jit-launch) specifies the number of blocks and the number of threads in each block. The [`naive` branch](#src-rmsnorm-L177) chooses 256 threads in each block. Each thread gets row `256 * block + tid`, so 4,096 rows need only 16 blocks. Inside a block, threads execute in [warps of 32](#ch01:sm-warp-simt). A thread’s position in its warp is its **lane**, from 0 to 31.

With 4,096 contiguous BF16 values per row, lane 0 begins at byte 0, lane 1 at byte 8,192 and lane 2 at byte 16,384. Each needs two bytes. In the [32-byte sector model](#ch02:transactions) the first load in that warp touches 32 distinct sectors. Give the warp a single row instead. The very same 32 lanes could read bytes 0 through 63 of an aligned row in just two sectors. Now we need a way to add contributions from different threads.

## One warp shares a row {#kr-warp}

The [launch for `warp`](#src-rmsnorm-L180) gives each row a block containing exactly 32 threads. Lane $l$ visits columns $l, l+32, l+64,\ldots$ until it reaches the width. This [thread–value layout](#ch05:tv) describes who visits each column. The physical row stays where it was.

Why change the test from five columns to **33**? Five fit in the first trip. So do 32. At 33, one lane has to come back. Keep the 3 at column 0. Place the 4 at 31, then move it to 32 without changing the width.

``` {.bash}
python3 kernels/rmsnorm/trace.py --stage warp --width 33 --other 31
python3 kernels/rmsnorm/trace.py --stage warp --width 33 --other 32
```

| Column of the 4 | Lane 0’s squares | Lane 31’s squares | Sum across the warp |
|---:|:---|:---|---:|
| 31 | $9+0$ | $16$ | 25 |
| 32 | $9+16$ | $0$ | 25 |

Each lane first adds its own squares in `local`. Then `cute.arch.warp_reduction_sum(local)` combines the 32 numbers and returns their sum to every lane. A [warp reduction](#ch02:shuffle) lets lanes exchange partial sums while the original columns stay in place. Even lanes with no valid input join with zero. Only lane 0 needs to write `inv[row]`. All lanes need the scale for their second pass.

::: {.lab-source file="kernels/rmsnorm/rmsnorm.py" lines="50-73" title="Follow col from the first stripe to the second in warp"}
:::

Both runs give $3/\sqrt{25/33+10^{-6}}=3.446735\ldots$, rounded to 3.453125 in BF16. Why did the answer grow from 1.34375? Extending the token with 28 real zeros reduced its mean square. Merely moving the 4 **within** that longer row then left its mean square alone.

The two runs test different mistakes. A lane that stops after its first trip misses the 4 in the second run. A lane that skips the reduction and uses its private subtotal can still get the first output right in that run. Lane 0 collected both numbers!

## Eight warps meet in eight shared slots {#kr-block}

At width 4,096 the warp kernel visits $4096/32=128$ columns per lane on each pass. Keep the rule that neighbors read neighbors, but put 256 threads on the same row. That gives each thread just 16 columns per pass. These 256 threads form eight warps. Each warp can combine its own numbers. How does warp 0 see warp 1’s total?

Return to the 33-column experiment. With 256 threads, the column loop advances by 256. Column 32 now belongs to **thread 32**, lane 0 of warp 1, on the first trip. The old warp reduction in warp 0 can see only 9.

If warp 0 uses that 9 for the whole row, the first output becomes $3/\sqrt{9/33+10^{-6}}\approx5.745$. To recover the correct 3.447, warp 0 needs the $4^2=16$ from warp 1. Warps 2–7 have no valid columns and contribute zero.

Give each warp one FP32 slot. Eight slots take $8\times4=32$ bytes in [shared memory](#ch01:memory-hierarchy), storage all the threads of this block can access. Watch the 16 cross from thread 32 to thread 1.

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

In the [block launch](#src-rmsnorm-L183) the grid still contains 4,096 blocks for 4,096 rows. Each thread still reads its inputs twice. With only 16 values per thread, could we just keep them until the scale arrives?

## Keep two packs of eight values per thread {#kr-vector}

The [`vector` kernel](#src-rmsnorm-L119) requests [128-bit copies](#ch02:vector) on complete packs. That is a choice made by the kernel author. Each BF16 value occupies 16 bits, so one copy carries eight values. With 256 threads we cover $256\times8=2048$ columns at a time. Call that slice of a row a **tile**. Two tiles cover 4,096 features exactly.

How do we hand each thread the right eight? This is the part of the CuTe code that changes the assignment.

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

At tile $t=1$, thread 0 has columns 2,048–2,055 and thread 1 has 2,056–2,063. At the other end, thread 255 has the last entry $2048+8\times255+7=4095$. A thread can find its source values with two calls.

``` {.python}
src = part.partition_S(cute.local_tile(x, (1, TILE), (row, t)))
frag = cute.make_fragment_like(src)
```

[`local_tile`](#ch05:thread37) selects the whole tile. `partition_S` selects this thread’s eight source positions within it. Both operations describe views. The data moves into thread-local storage at `cute.copy(atom, src, frag)`. Each tile can reuse `frag` once the thread has put its inputs in `saved[t, j]` and accumulated their squares. The extra tile index keeps the first eight values safe when the next eight arrive.

### What if a pack runs off the end? {#kr-tail}

Choose **2,051** features. Put the 3 at column 0, the 4 at column 2,050 and zeros everywhere else in the row. Only three features remain after the first full tile. The driver aligns the first row to 16 bytes and rounds the storage distance between row starts, the [pitch](#ch02:a-misaligned-start-even-a-contiguous), up to a multiple of eight BF16 values. The next row begins $257\times8=2056$ positions later.

The five padding positions contain `NaN` on input and `-99` on output. On trip 1, thread 0 starts at `base = 2048`. Its test for a wide copy fails because $2048+8>2051$. The `vector` kernel now checks `base + j < D` **before each scalar read**.

| Position `j` | Column | Input storage | Thread 0’s `saved[1, j]` | Output action |
|:---|:---|:---|:---|:---|
| 0–1 | 2,048–2,049 | 0 | 0 | Store zeros |
| 2 | 2,050 | 4 | 4 | Store the scaled, weighted 4 |
| 3–7 | 2,051–2,055 | `NaN` | 0 | Leave `-99` untouched |

The five zeros in the last line come from the thread’s own initialization. Using the five values in memory would turn the sum of squares into `NaN`. The output loop applies the same guard to weight reads and stores.

Thread 0 still has the 3 from trip 0. Its two packs contribute $3^2+4^2=25$, the entire sum of squares. With unit weight, the first output is $3/\sqrt{25/2051+10^{-6}}\approx27.17167$. Dividing by the pitch would give 27.20476. These round to **27.125** and **27.25** in BF16.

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

At width 4,096 thread 0 needs its two packs at relative byte offsets 0 and $2048\times2=4096$, written `0x1000` in hexadecimal. Predict two wide input loads before the scale, two wide weight loads and two wide output stores. A later load by itself would be ambiguous. Is it fetching `x` again or fetching `w` for the first time?

In the [recorded B300 disassembly](#rmsnorm-sass), the first pack arrives in registers `R8` through `R11`. The 3 is widened into `R0` and squared. After both barriers the multiply uses that same `R0` and the scale in `R16`. The later load supplies the weight. This evidence comes from the machine instructions, called [SASS](#ch03:sass), for one build. The code also contains instructions for short packs. An aligned, full tile takes the wide path.

## Fuse the residual addition without changing the row {#kr-fusion}

Bring the caller back. It has **two** inputs, `x` and `r`, and needs both the sum `h` and the normalized result `y`. In [`split`](#src-rmsnorm-L226), `torch.add(x, r, out=h)` fills the buffer. The `vector` kernel reads it on the same [CUDA stream](#ch13-pytorch-streams-and-pointers), which orders the two operations. The fused version can save that read. Can it save the write as well? The next residual connection still needs `h`.

Follow the [`fused` branch of `prepare`](#src-rmsnorm-L216) back into [the launcher in `fused.py`](#src-fused-L153). The driver binds the six tensor views to a compiled function directly. The model-facing call goes through the custom operator and its cache. Both paths reach the same `_fused_add_rmsnorm_1pass_kernel`.

### Where does the 4 go on the second trip? {#kr-loops}

Take the [4,096-column GPU example](#kr-entry). The launcher's `thr_layout` and `val_layout` still assign eight neighbors to a thread. This launcher leaves `num_bits_per_copy` unspecified, so the eight-position assignment alone cannot tell us which load width the compiler chose. The [kernel setup](#src-fused-L43) uses `tiled_copy.get_slice(tid)` to recover one thread’s assignment. Its first slice `t0` determines the shapes of five private fragments, one each for the update, residual, weights, normalized output and temporary sum. The extra `rH_cache` has room for **both** trips.

Read [the first loop](#src-fused-L68) with `row = 0`, `t = 0` and `tid = 0`. The source slices `tXgX` and `tRgR` name columns 0–7 in the two inputs. `tHgH` names those columns in the output `h`. The first two copies bring 1 and 2 into position 0 of `rX` and `rR`. Follow the three uses of their rounded sum `hq`.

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

Trip 1 overwrites the temporary in thread 0 with zeros. Its 3 is safe in `rH_cache[0, 0]`. At the same time thread 1 receives the 4 in `rX[0]` and zero in `rR[0]`. Its own `rH_cache[1, 0]` holds 4. Both integers survive BF16 conversion exactly.

Follow position `j = 0` in each thread. All seven other positions in each pack are zero.

| Thread | `rH_cache[0, 0]` | `rH_cache[1, 0]` | Final `local_sq` |
|:---|---:|---:|---:|
| 0 | 3 | 0 | $3^2+0^2=9$ |
| 1 | 0 | 4 | $0^2+4^2=16$ |
| 2–255 | 0 | 0 | 0 |

Threads 0 and 1 belong to the same warp. Its subtotal is $9+16=25$ even though the two contributions arrived on different trips.

The [two barriers](#src-fused-L101) now have familiar jobs. When the first completes, `sWarp[0]` holds 25. Warp 0 combines it with seven zeros. Thread 0 computes `rstd` and writes it twice. Why twice? `sWarp[0]` passes the scale to the other threads after the second barrier. `mRstd[row]` makes it available outside the block after the kernel finishes.

In [the second loop](#src-fused-L116), `tWgW` selects the weights from **row 0** while `tYgY` selects the destination in **the current token’s row**. With unit weights and `rstd` about 12.79895, thread 0 recovers the 3 on trip 0 and computes $3\,s\approx38.39685$. Thread 1 recovers the 4 on trip 1 and computes $4\,s\approx51.19581$. The BF16 stores give **38.5** at column 0 and **51.25** at column 2,056, as in [the original call](#kr-entry).

This explains the name **single-pass** despite the two loops. The first reads `x` and `r` once. The second only needs to fetch `w` from global memory.

**Does the last tile have 2,048 valid positions?** The fused full-tile branch checks `(t + 1) * TILE_COLS <= D` for the entire block. For width 2,051, trip 1 fails that test. The [tail path](#src-fused-L85) uses an [identity tensor](#ch02:identity-tensor-predication) whose entries are their own matrix coordinates. Partitioning those coordinates like the data gives each thread a list it can check before loading a single value. For thread 0 the flags in `pred` are true at positions 0–2 and false at 3–7. Every other thread gets eight false flags. The kernel guards both input copies, the sum, the write to `h` and, in the [output tail](#src-fused-L127), the weights and normalized stores. Thread 1 still participates in the reduction. It may hold eight important values from trip 0.

::: {.lab-source file="kernels/rmsnorm/fused.py" lines="30-160" title="Follow hq into both outputs in the fused kernel and its launcher"}
:::

### Why round before squaring? {#kr-rounding}

The sum $1+2=3$ survives conversion to BF16 exactly. That makes it a poor test of [when the conversion happens](#ch14:the-math). Instead add $1/256$ to 1. Both inputs are exactly representable. The sum lies halfway between 1 and $1+1/128$. Rounding to nearest with ties to even selects 1. The split version writes 1, so that is the input the normalization sees.

Use the five-feature row `[a, 0, 0, 0, 1]` with unit weights. For the first output we need $s=1/\sqrt{(a^2+1)/5+10^{-6}}$ and then $a\,s$. Both possible products lie between 1 and 2, where BF16 values are $1/128$ apart. Multiply the product by 128 to see which grid point is closest.

| Value used for $a$ | Scale $s$ | $128\,a\,s$ | Stored first output |
|:---|---:|---:|---:|
| Rounded sum $1$ | 1.58113685 | 202.386 | $202/128=1.578125$ |
| Raw sum $1+1/256$ | 1.57805173 | 202.780 | $203/128=1.5859375$ |

Both kernels must produce **1.578125**. Keeping a little extra precision for the normalization would silently feed the next layer a different row from the one saved for the skip connection. Run the two implementations in the CPU model. The line labeled `unrounded` deliberately makes this mistake.

``` {.bash}
python3 kernels/rmsnorm/trace.py --stage split
python3 kernels/rmsnorm/trace.py --stage fused
```

### What does a training step save? {#kr-training}

To ask PyTorch for gradients, the driver calls [the training wrapper](#src-fused-L306) with `FusedAddRMSNormCute.apply(x, r, w, eps)`. Its forward method calls the same operator as before, returns `y, h` and saves `h, rstd, w`. The wrapper can recover each scaled feature from those three quantities. It can also account for a loss that uses `h` directly.

Start with a loss equal to just `y[0]` on the five-feature row, with all weights one. Does the 4 at the far end receive a gradient? Increasing it makes the scale smaller and shrinks the first output. The gradient there must be **negative**. To work out how negative, name the gradients arriving at the two outputs `gy` and `gh`. For one token, set $a_j=gy_j\,w_j$. The first step in [`backward`](#src-fused-L315) names this product `gw_`. The weight gradient itself is `dw` on the last two lines.

Each $h_j$ affects its own product directly. It also affects **every** product through $s$. Differentiating $s=(\sum_j h_j^2/D+\epsilon)^{-1/2}$ gives $\partial s/\partial h_j=-h_j s^3/D$. All uses of the scale contribute to a single sum, called `dot`. The derivative of the smooth normalization evaluated at the saved values is

$$
\mathrm{dot}=\sum_i a_i h_i,
\qquad
dh_j = s\,a_j - \frac{s^3}{D}\,h_j\,\mathrm{dot} + gh_j .
$$

For `y[0]` alone, `dot` is 3 and `gh` is zero. At the far end $a_4=0$, so the only contribution is $-3\times4\times s^3/5$. What if the loss also adds `h[4]`? The forward values stay identical, but the gradient at feature 4 should rise by exactly one. Check both predictions by perturbing the 4 in ordinary floating-point arithmetic.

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

Expect −0.21466 and +0.78534. A perturbation this small could disappear in a BF16 conversion. The wrapper propagates the gradient through the cast and uses FP32 arithmetic for the [backward rule](#ch10:rmsnorm-backward). Both `x` and `r` receive `dh` because each enters the addition with coefficient one. One shared weight serves a whole column, so `dw` adds `gy * h * rstd` down the rows. The fourth result is `None` for the fixed epsilon.

::: {.lab-source file="kernels/rmsnorm/fused.py" lines="306-325" title="Find the dot product and the direct residual gradient in backward"}
:::

There are [two separate tests](#src-fused-L443) in `fused.py`. The first puts the custom operator in a compiled forward function. The second supplies **both** `gy` and `gh` to the training wrapper and compares `dx`, `dr` and `dw` individually with an FP64 autograd calculation. It requires a relative norm error below 0.02 for each. A successful forward compilation alone could miss a dropped `gh`.

## Design a row that keeps exposing the bug {#kr-audit}

Go back to the test that caught the missing warp. Does a 3 in column 0 and a 4 in column 32 still force two warps to cooperate in the vector kernel?

| Assignment | Who owns column 32? | Can the owner of column 0 see both squares in its warp? |
|:---|:---|:---|
| One warp, scalar | Lane 0 on trip 1 | Yes |
| Eight warps, scalar | Thread 32, warp 1 | No |
| Eight warps, packs of eight | Thread 4, warp 0 | Yes |

Moving the 4 across the old boundary no longer tests the block reduction. To repair it, **invert the column formula**. For the vector kernel divide the column by 2,048 to find the tile, divide the remainder by eight to find the thread and divide the thread number by 32 to find the warp. The remainders give the position in the pack and the lane. This is the same [inverse layout calculation](#ch14:cute-dsl) you can use when the data is dense and a single output fails.

Put the 3 at column 257 of a 4,096-column row. Why 257? In the scalar block it belongs to thread 1 on the second trip. In the vector block it is position 1 of thread 32’s very first pack. The same 3 has just switched from warp 0 to warp 1.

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

Look for `[16, 9, ...]` and then `[0, 25, ...]`. Both give 38.5 for the stored output. To stress several [assignments](#rmsnorm-audit) with one test, include a third design where each thread takes 16 consecutive columns. One warp of that design covers $32\times16=512$ columns. Put the 4 just into the next group at $512+32=544$. The extra 32 also advances a warp in the scalar block.

| Assignment | Thread holding 3 at 257 | Thread holding 4 at 544 | Warp pair |
|:---|---:|---:|:---|
| Scalar, step of 256 | 1 | 32 | 0 and 1 |
| Sixteen consecutive values | 16 | 34 | 0 and 1 |
| Packs of eight across two tiles | 32 | 68 | 1 and 2 |

The missing 16 changes the answer even before rounding. With $\epsilon=0$, warp 0 alone would give $3/\sqrt{9/4096}=64$ in the first assignment. The full row gives $3/\sqrt{25/4096}=38.4$. Check the two thread numbers and the two warp numbers for all three assignments.

``` {.bash}
python3 kernels/rmsnorm/check.py
```

The [interleaved kernel](#src-interleaved-L38) implements the first assignment for rows of exactly 4,096 features. Each thread keeps 16 sums in registers. After the barrier, every thread reads all eight warp totals. With `c = k * 256 + t` in both loops, thread 1 reads column 257 on its second visit and writes the normalized result to column 257.

Change only the first loop to `c = t * 16 + k`. Now thread 16 reads column 257 on its second visit, but it still writes that value to column $256 + 16 = 272$. The row total can be right while an individual output goes to the wrong column. The [driver](#src-interleaved-L129) checks the saved sum and the normalized output separately.

``` {.bash title="Run the fixed-width kernel on a B300"}
python3 kernels/rmsnorm/interleaved.py
```

## Check six implementations and compare their times {#kr-timing}

The [GPU driver](#src-rmsnorm-L234) runs two different experiments. The first four kernels take a row that is already available. The last two must produce that row as well. In either experiment the first row contains the 3 and the 4 at opposite ends after addition, if any. With the [GPU environment](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/kernels/rmsnorm#gpu-setup) set up, try the awkward width before timing anything.

``` {.bash}
python3 kernels/rmsnorm/rmsnorm.py --shape 7 2051 --check-only
python3 kernels/rmsnorm/rmsnorm.py
```

Seven rows leave room for a hand calculation, an all-zero row to check epsilon and five random rows. For `naive` they also leave most threads in the last block with no work. At width 2,051 the input padding contains `NaN` so accidentally **using** an extra value can spoil the sum. The output padding must keep its initial marker `-99`. An extra read that gets discarded can evade both checks.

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

**Why does fusion save only 1.716 µs?** Count the large matrices. Each holds $4096^2\times2$ bytes, or 32 MiB. Both versions read `x` and `r` and write `h` and `y`. The split version reads `h` once more. Omitting the common weights and scales, we cut the logical traffic from 160 to 128 MiB, a 20% saving. The median time fell by about 5.6%. A read of a recently written row may hit in cache, and keeping more values live can cost registers. The timer alone cannot distinguish those effects. Check [DRAM traffic](#ch11:ncu) and [register use](#ch01:occupancy-b300) before attributing the difference to either.

**When does the row grow too wide to keep?** The [six-stage driver](#src-rmsnorm-L285) limits $D$ to 8,192. A 32,768-feature token would need 16 trips, or 128 saved BF16 values per thread. The [two-pass variant](#src-fused-L167) in `fused.py` chooses to write `h` while accumulating the squares and read it back after the barriers. It still computes both outputs in one kernel. In exchange for the extra read, the number of values each thread keeps across the barriers stays fixed as the row grows.

The 3 had to survive until the 4 could affect it. We began by reading the 3 twice. We ended with a copy held by one thread, a single subtotal from each warp and one scale shared by the row. The caller still receives the 3 in `h`. Its normalized copy in `y` is now ready for the projection.
