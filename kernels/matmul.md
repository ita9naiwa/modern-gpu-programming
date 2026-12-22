# Matrix multiplication (GEMM) {#kernel-matmul}

::: chapterlead
A projection should return 44 at row 17, column 2. A faster kernel returns 14. The second multiply worked. Did the first two numbers ever meet? If they did, where did the kernel keep their 30 while it waited for the 14?
:::

## Plant two products in a projection {#km-probe}

A transformer has [normalized](#kernel-rmsnorm) a batch of tokens. Now a learned weight matrix mixes each token’s features into new ones. Pick one output feature of one token. Multiply each input feature by its weight and add the products. That dot product is the entire job for one cell of `C = A @ B`, the form of general matrix multiplication (GEMM) we will implement.

Let $M$ count tokens, $K$ input features and $N$ output features. A is $M × K$, B is $K × N$, and C is $M × N$. Token 17 supplies the row `A[17, :]`. Output feature 2 selects the column `B[:, 2]`. Both have length $K$.

$$C[17,2]=\sum_{k=0}^{K-1} A[17,k]\,B[k,2].$$

**Make a failure easy to read.** Dense data gives us hundreds of places to look. Replace it temporarily with four small integers, all exactly representable in the precisions used below. Use 512 for all three dimensions so even the largest output tiles fit evenly. Index from zero.

``` {.python numpy="km_projection"}
import numpy as np

A = np.zeros((512, 512), dtype=np.int32)
B = np.zeros_like(A)
A[17, 3],  B[3, 2]  = 6, 5
A[17, 67], B[67, 2] = 2, 7
C = A @ B
assert C[17, 2] == 44 and np.count_nonzero(C) == 1
```

**Why 3 and 67?** In the final kernel, one block of threads computes a rectangle of 128 rows and 256 columns of C. That is $128 × 256=32{,}768$ dot products. To avoid fetching all 512 features at once, the block takes 64 terms of every dot product at a time. This is the **tile depth**. The first tile covers 0–63. The next starts at 64, so $67=64+3$ puts the 2 exactly where the 6 was within its tile. We can check the position and the tile number separately.

Here is that block’s work in NumPy. Each `@` takes a $128 × 64$ slice and a $64 × 256$ slice. The inner 64 disappears into the sum. The output keeps its shape through all eight trips.

``` {.python numpy="km_projection"}
tile = np.zeros((128, 256), dtype=C.dtype)
history = []
for k in range(0, 512, 64):
    update = A[:128, k:k+64] @ B[k:k+64, :256]
    tile += update
    history.append((int(update[17, 2]), int(tile[17, 2])))
assert history == [(30, 30), (14, 44)] + [(0, 44)] * 6
assert np.array_equal(tile, C[:128, :256])
print("Added, kept", history)
```

The first 30 must live longer than the two inputs that made it. We will move that sum from one thread’s variable into a group of registers and eventually into Blackwell tensor memory. The 6 and the 5 have a different journey. First many threads fetch them separately. Then threads cooperate to move them, and finally hardware moves whole tiles.

The [CuTe Python driver](#km-check) tests this same input in eleven calls, counting two versions of step 10. Steps 1–8 change how threads move data and reuse it. Step 9 gives whole rectangles to a matrix instruction. Step 10 hands the copies and the running sum to dedicated hardware. To read the final implementation first, follow the [host call](#km-program) into [the Blackwell kernel](#km-blackwell). Run the CPU trace from the repository root or the unpacked lab folder. It uses only Python. Keep its output beside the chapter.

``` {.bash}
python3 labs/ch07/trace.py
```

Read the eight `step` rows as answers to “Who writes `C[17,2]`?” Later rows distinguish the writer of an input, the lane that receives it and the owner of the sum. The trace predicts indices and values. Timing the GPU needs a separate run.

### Follow the program from its entry point {#km-program}

On a B300, `python3 labs/ch07/gemm.py --steps 10b --probe` selects just the final version. On a CPU you can read the same call in the files below and use the trace for the arithmetic.

| Open this file in `labs/ch07/` | What to follow |
|:---|:---|
| [`gemm.py`](#src-gemm-L131) | `main` makes inputs, chooses a step, gets a callable from [`compile_step`](#src-gemm-L79), runs it and checks `c`. |
| [`cute.py`](#src-cute-L42) | The [`LAUNCH` table](#src-gemm-L70) selects these kernels for steps 1–6, 8 and 9. Step 7 is [`warp_tile`](#src-gemm-L26) in `gemm.py`. |
| [`cute_blackwell_dense_gemm.py`](#src-cute_blackwell_dense_gemm-L114) | Steps 10a and 10b configure the same class. Follow `DenseGemmKernel.__call__` to `kernel`, then `epilogue_tma_store`. |

Here is the 10b call condensed from the driver. [`inputs(512, True)`](#src-gemm-L119) plants the same four numbers on the GPU. It stores each in BF16, a two-byte floating-point format. Expanding them to FP32 for the reference retains their values. `bnk` gives each weight column its own contiguous row. The reference keeps the original B. We will explain the layout when the first matrix instruction needs it.

``` {.python title="Inside gemm.py with its imports and helpers"}
a, b = inputs(512, True)
ref = a.float() @ b.float()
bnk = b.T.contiguous()
c = torch.empty_like(ref)
run = compile_step("10b", a, bnk, c)
c.fill_(float("nan"))
run()
torch.testing.assert_close(c, ref, atol=0, rtol=0)
```

`from_dlpack` gives CuTe a view of each PyTorch tensor. [`cute.compile`](#ch03:pipeline) specializes the operation for these arguments. The returned `run` calls the compiled function with the same buffers. This driver uses square matrices whose side is a positive multiple of 256. That restriction keeps even the paired output tiles full. The 128-term dot products later in the chapter are CPU experiments.

For a first look inside `run`, choose step 1. [`@cute.jit`](#ch01:jit-launch) marks `launch_naive`, which decides how many groups of threads to launch. `@cute.kernel` marks `sgemm_naive_kernel`, the program each of those threads runs. In later steps, ask the same two questions. Which piece of C does the launcher assign to a block? Which part of that piece does this thread write?

::: {.lab-source file="labs/ch07/gemm.py" lines="70-101" title="Select an operation, adapt the tensor views and compile the call"}
:::

:::: {#km-dot-test .checkpoint}
Can a tile boundary change the answer?

Move the 2 and the 7 together to position 63. Try depths 32, 64 and 128. How many tiles make a nonzero contribution? Now leave the 2 at 67 and move just the 7 to 63. Could a wider tile bring the 14 back?

::: solution
At depth 32 the products occupy tiles 0 and 1. At 64 and 128 both fit in tile 0. All three answers are 44. Moving only the 7 gives 30 even at depth 128. The 2 and the 7 now multiply zeros at their respective positions. A tile groups terms for processing. Within it, the two factors of each term must still have the same $k$.
:::
::::

## Steps 1 and 2 · Which direction should a warp read? {#km-warp}

Give a single thread one dot product. This excerpt from [`sgemm_naive_kernel`](#src-cute-L42) is the part that stays the same in both steps.

``` {.python}
acc = cutlass.Float32(0.0)
for k in range(K):
    acc = acc + mA[row, k] * mB[k, col]
mC[row, col] = acc
```

`acc` is the **accumulator**, the value retained for the next addition. `mA`, `mB` and `mC` are [CuTe tensors](#ch05:tensor). Each combines storage with a layout that translates coordinates into offsets. The first eight kernels use row-major FP32 arrays. Moving right one column advances one four-byte value. Moving down one row advances 512 values, or 2,048 bytes.

Where do `row` and `col` come from? A [block](#ch01:sm-warp-simt), also called a CTA, contains threads that can share data and wait for one another. These first two launchers choose `block=(32, 32, 1)`, enough threads for a $32 × 32$ output square. Hardware groups 32 consecutive thread numbers into a **warp**. The position within that warp is the **lane**. Here the x coordinate varies first, so thread `32*ty + tx` has warp `ty` and lane `tx`.

Stay in block `(0,0)`. Which warp contains our answer?

| Assignment | Row and column | Warp | Lane | Thread |
|:---|:---|---:|---:|---:|
| Step 1 | `row = tx`, `col = ty` | 2 | 17 | $32 × 2 + 17 = 81$ |
| Step 2 | `row = ty`, `col = tx` | 17 | 2 | $32 × 17 + 2 = 546$ |

::: {.lab-source file="labs/ch07/cute.py" lines="42-65" title="Step 1 · Map x to a row in the kernel and its launch"}
:::

::: {.lab-source file="labs/ch07/cute.py" lines="71-94" title="Step 2 · Map x to a column and swap the grid axes"}
:::

**Why should the other 31 lanes matter?** At $k=3$, lane 17 of warp 2 in step 1 fetches the 6. Its neighbors fetch `A[16,3]` and `A[18,3]`. The warp’s addresses are so far apart that no two share a [32-byte sector](#ch02:transactions), the aligned unit we count for one warp memory instruction. All lanes want the same `B[3,2]`, so that load needs only one sector.

In [step 2](#src-cute-L71) the warp reads in the other direction. All lanes in warp 17 want the 6. For B they ask for `B[3,0:32]`. An aligned sector holds $32/4=8$ floats, so four cover the whole row segment. This grouping of nearby requests is [coalescing](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory).

``` {.python numpy="km_sectors"}
import numpy as np

lane = np.arange(32)
def sectors(offsets):
    return np.unique(offsets // 8).size  # FP32 offsets, aligned bases

def counts(row, col, pitch=512):
    return (sectors(row * pitch + 3), sectors(3 * pitch + col),
            sectors(row * pitch + col))

down = counts(lane, np.full(32, 2))
across = counts(np.full(32, 17), lane)
assert down == (32, 1, 32) and across == (1, 4, 4)
print("A load, B load, final C store", down, across)
```

The input count falls from $32+1=33$ to $1+4=5$ at this step of the loop. Count the C store separately because it happens once after all 512 iterations. These counts describe aligned warp requests. A cache can satisfy a request without fetching it from device memory again.

Now look beyond warp 17. The warp computing row 18 needs the **same** 32 entries of B. So do the other 30 warps. Could one group of threads fetch them for everybody?

## Step 3 · Share the 5 across 32 rows {#km-block}

Take the first 32 positions along K. Every result in the block’s $32 × 32$ rectangle needs a piece of one row of A and one column of B. Together the threads need just two $32 × 32$ squares. That is $2 × 32 × 32 × 4=8{,}192$ bytes. Place them in [shared memory](#ch06:intuition), a buffer the threads of this block can all access. Each of 1,024 threads [loads one A and one B](#src-cute-L113).

``` {.python}
for bk in range(0, K, 32):
    sA[ty, tx] = mA[row, bk + tx]
    sB[ty, tx] = mB[bk + ty, col]
    arch.sync_threads()
    for k in cutlass.range_constexpr(32):
        acc = acc + sA[ty, k] * sB[k, tx]
    arch.sync_threads()
```

`bk` is the first global feature of this tile. `k` now counts positions **inside** it. The fixed loop bound in `range_constexpr` lets CuTe expand those 32 updates during compilation. For `bk = 0` and `k = 3`, follow the two shared slots backward from the multiply.

| Value needed by thread 546 | Writer’s `(ty, tx)` | Writer | Who can reuse it? |
|:---|:---|---:|:---|
| `sA[17,3] = 6` | `(17,3)` | 547 | All 32 output columns of row 17 |
| `sB[3,2] = 5` | `(3,2)` | 98 | All 32 output rows of column 2 |

Thread 546 itself loaded `A[17,2]` and `B[17,2]`, both zero. The first [block barrier](#ch04:step3) lets thread 546 consume **other threads’ writes**. The second prevents those writers from starting the next tile while a slow reader still needs this one. A warp-only wait cannot coordinate thread 98 in warp 3 with thread 546 in warp 17.

::: {.lab-source file="labs/ch07/cute.py" lines="100-130" title="Step 3 · Allocate the two squares and protect the readers on both sides"}
:::

At `bk = 32` the same slots contain zeros. At `bk = 64` they contain 2 and 7. Through both changes, thread 546’s private `acc` keeps the 30. Moving the initialization inside the `bk` loop would make the final answer depend only on the last square.

The block now fetches each input once per tile. Inside the block each additional output still requires its own pair of shared reads per term. Can the thread that has just read a 5 use it more than once?

## Steps 4 and 5 · Get more products from each shared read {#km-registers}

**Step 4 gives the thread a column of eight answers.** At one position along K [read one B value](#src-cute-L161) into `b_val`, then multiply it by eight A values. Keep eight running sums in `res`. These are private [register tiles](#ch04:step4-5). With a $64 × 64$ output tile, the block needs $64 × 64 / 8=512$ threads. Choose a depth of eight so the $64 × 8$ A tile and $8 × 64$ B tile each give those 512 threads exactly one value to copy.

Which thread writes row 17? Row group `17 // 8 = 2` covers rows 16–23. Column 2 picks thread $2 × 64 + 2=130$. Within the group, `17 % 8 = 1`. At `dot = 3`, `b_val` is 5. The second of the eight updates adds $6 × 5$ to `res[1]`.

::: {.lab-source file="labs/ch07/cute.py" lines="136-177" title="Step 4 · Load b_val once for eight entries of res"}
:::

**Step 5 uses both directions.** Give a thread eight rows and eight columns. At one `dot`, [load eight A values](#src-cute-L211) into `regM` and eight B values into `regN`. Every pair updates one of 64 sums. This is an **outer product**. It uses 16 shared input values for 64 multiply-adds.

``` {.python}
for i in cutlass.range_constexpr(8):
    for j in cutlass.range_constexpr(8):
        acc[i, j] = acc[i, j] + regM[i] * regN[j]
```

The block now covers $128 × 128$ cells. Sixteen thread groups fit along each edge, giving 256 threads. Group `(17 // 8, 2 // 8) = (2, 0)` picks thread $2 × 16+0=32$. Its outputs are rows 16–23 and columns 0–7. The 44 belongs at `acc[1,2]`.

Would this thread use the 6 again if a neighboring output actually needed it? Turn on row 16 and column 1. Keep just those two rows, two columns and the only two active features. The small arrays below give the relevant entries of the 8-by-8 register tile.

``` {.python numpy="km_outer"}
import numpy as np

# A rows 16,17 at k=3,67. B columns 1,2 at the same k.
A = np.array([[1, -2], [6, 2]])
B = np.array([[3, 5], [-1, 7]])
acc = np.zeros((2, 2), dtype=int)
for p in range(2):
    contribution = A[:, p, None] * B[None, p, :]
    acc += contribution
    print("Added", contribution, "running", acc)
assert np.array_equal(acc, A @ B)
assert acc.tolist() == [[5, -9], [16, 44]]
```

The first update uses the 6 in both $6 × 3=18$ and $6 × 5=30$. The second changes those results to $18-2=16$ and $30+14=44$. A bug that swaps the two output columns now leaves a recognizable 16 where we expected 44.

::: {.lab-source file="labs/ch07/cute.py" lines="183-233" title="Step 5 · Fill the two vectors and update the 8 × 8 register tile"}
:::

Reset the neighbors to zero for the original probe. The price of reuse is 64 live sums per thread, plus its inputs and addresses. Larger tiles can limit how many blocks [fit on an SM](#ch01:occupancy-b300). There is another opportunity before asking for more sums. A depth of eight gives each block $128 × 8=1{,}024$ A values to copy. Dividing by 256 threads gives **four** per thread. Can we fetch all four together?

## Steps 6 and 7 · Separate the copy from the result {#km-copies}

Four adjacent FP32 values occupy $4 × 4=16$ bytes, or 128 bits. With an aligned starting address, step 6 asks CuTe for a [128-bit copy](#ch02:vector). An eight-value A row in this tile needs two copy threads. The 128 rows therefore need $128 × 2=256$ threads, exactly the number we have.

``` {.python}
atom128 = cute.make_copy_atom(
    cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
)
tcA = cute.make_tiled_copy_tv(
    atom128,
    cute.make_ordered_layout((128, 2), order=(1, 0)),
    cute.make_ordered_layout((1, 4), order=(1, 0)),
).get_slice(tid)
```

The [atom](#src-cute-L256) describes one copy. The two [thread and value layouts](#ch05:tv) say **where the threads start** and **what each one takes**. The second axis varies fastest in both. Thread 34 is the first of two threads in row `34 // 2 = 17`. It takes columns 0–3. The 6 is its fourth value.

Find the tile before assigning the thread. [`zipped_divide`](#ch05:tile-slicing) splits a tensor index into a position inside one tile and a pair of tile numbers. `None` keeps an entire axis. In the first block `by=0`, and `kt` selects the trip along K.

``` {.python}
gA_tiles = cute.zipped_divide(mA, (128, 8))
gA_k = gA_tiles[(None, None), (by, kt)]
cute.copy(atom128, tcA.partition_S(gA_k), rA_vec)
for c in cutlass.range_constexpr(4):
    sA[a_col4 + c, a_row] = rA_vec[c]
```

`partition_S` picks the source positions for this thread. Selecting a view moves no data. [`cute.copy`](#src-cute-L285) does. Read the last line carefully. Thread 34 places the 6 in `sA[3,17]`, offset $3 × 128+17=401$ **FP32 elements** from the start of this shared tile. Why reverse the indices? At fixed `dot=3`, thread 32 wants A rows 16–23. Now `sA[3,16:24]` gives it eight adjacent values. B already has adjacent columns. Thread $3 × 32 + 0=96$ copies columns 0–3 of B row 3, including the 5.

::: {.lab-source file="labs/ch07/cute.py" lines="239-314" title="Step 6 · Find thread 34’s copy and thread 32’s read of offset 401"}
:::

**What if a whole warp owns a square?** Step 7 tries another way to distribute those $128 × 128$ results. Split them into four $64 × 64$ quadrants and assign a warp to each. Each lane now owes $64 × 64 / 32=128$ outputs. Keep eight rows and supply 16 columns per lane.

In [`warp_tile`](#src-gemm-L33) four adjacent lanes share eight rows. Each takes four consecutive columns, covering 16 columns together, then repeats in the next strip of 16. The first group covers rows 0–7, the second 8–15, the third 16–23. The first lane of that third group is lane 8.

``` {.text}
warp 0, lane 8              strip 0    strip 1    strip 2    strip 3
local j                     0–3        4–7        8–11       12–15
column = 16*(j//4) + j%4    0–3       16–19      32–35      48–51
```

For lane 8, `acc[1,2]` goes to `C[17,2]` and `acc[1,6]` to `C[17,18]`. Using `j` directly for the store would send the second answer to column 6, already assigned to another lane. Look for the same column calculation in the B read and the C write.

::: {.lab-source file="labs/ch07/gemm.py" lines="26-67" title="Step 7 · Find both uses of the strip index in warp_tile"}
:::

Four warps mean 128 threads. Each now copies eight scalar values per operand. [Warp tiling](#ch04:step7) changed the copies and doubled the sums per thread. To try overlapping the copies with arithmetic, step 8 goes back to the 256-thread assignment of step 6.

## Step 8 · When may we overwrite the 6? {#km-pipeline}

So far we load a tile, wait for it, compute and wait again before refilling it. Can we fetch the next tile while multiplying the current one? Reserve **two slots**, each holding $128 × 8$ values of A and $8 × 128$ of B. Each pair costs 8 KiB in FP32. Two slots cost 16 KiB.

The copy now uses `cpasync.CopyG2SOp()`. It asks for an [asynchronous transfer](#ch04:step8) from global to shared memory. In this version four adjacent values go straight to four adjacent slots. A stays in row order. Follow our 6 to `sA0[17,3]`, offset $17 × 8+3=139$. The previous offset 401 belonged to the transposed layout.

First [issue both copies](#src-cute-L363) for tile 0 and commit them as a group per thread. In each iteration, launch the next pair into the opposite slot if another tile exists. Here are selected rows of the schedule for $512/8=64$ tiles.

| Compute tile | Start copying | Read from | `wait_group` | Running sum after the read and multiply |
|---:|:---|:---|---:|---:|
| 0 | 1 into slot 1 | Slot 0 | 1 | 30 |
| 1 | 2 into slot 0 | Slot 1 | 1 | 30 |
| 7 | 8 into slot 0 | Slot 1 | 1 | 30 |
| 8 | 9 into slot 1 | Slot 0 | 1 | 44 |
| 63 | Nothing | Slot 1 | 0 | 44 |

Why can [the wait argument](#src-cute-L377) be 1? Each thread has committed the copies in order. [Waiting with 1](#async-wait-groups) permits only its newest group to be outstanding. All older groups must be done. The threads meet at a block barrier so each can read what its neighbors copied. On the last trip the newest group is exactly the one we need, so we wait with 0. The second barrier after the multiplies prevents a fast thread from refilling a slot still being read.

::: {.lab-source file="labs/ch07/cute.py" lines="320-414" title="Step 8 · Trace the initial commit, alternate slots and drain the last copy"}
:::

**Reproduce the 14.** Suppose a reader keeps a view of slot 0 and gets delayed. A writer replaces the 6 with `A[17,19] = 0` from tile 2. Which value will the reader multiply by 5?

``` {.python numpy="km_slot"}
import numpy as np

a = np.zeros(512, dtype=int)
a[[3, 67]] = [6, 2]
slot = a[:8].copy()
view = slot[:]
taken = view.copy()
slot[:] = a[16:24]
assert taken[3] * 5 + a[67] * 7 == 44
assert view[3] * 5 + a[67] * 7 == 14
print("Before and after overwrite", taken[3], view[3])
```

This is one possible [order of reads and writes](#gemm-pipeline) in broken code. A GPU race can give other outcomes too. The barrier lets the correct kernel reuse slot 0 many times. The 30 is already in thread 32’s `acc[1,2]`, safely outside both slots.

:::: {#km-slot-test .checkpoint}
Will the 2 land in the same slot as the 6?

For a depth of eight, compute the tile number, slot number and position inside the tile for $k=67$. Repeat with depth 64 and the same two-slot schedule.

::: solution
At depth eight, `divmod(67, 8)` gives `(8, 3)`. Tile 8 uses slot 0, just like tile 0. At depth 64 the result is `(1, 3)`, so the second pair uses slot 1. Only the local position 3 stayed the same. This is the change in the next kernel.
:::
::::

## Step 9 · Place a tile where the matrix load can read it {#km-address}

Until now each thread has issued scalar multiply-adds. A [Tensor Core](#ch04:step9) instruction can update a whole rectangle of sums for a warp. Its inputs must be in particular registers of particular lanes. We need to plan the shared memory layout for the instruction that will fill those registers.

First change the input storage. The driver rounds both inputs to BF16 once. Steps 1–8 use FP32 expansions of those rounded values. Step 9 reads the two-byte BF16 values directly, still accumulating in FP32. To read consecutive features of a weight column together, the driver packs B with `bnk = b.T.contiguous()`. The weight `B[3,2]` becomes `bnk[2,3]`. One row of either stored operand now runs along K.

The kernel chooses 64 features per trip. A row takes $64 × 2=128$ bytes. A [16-byte copy](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async) carries eight BF16 values. Eight copy threads fill a row. All 256 threads cover 32 rows, repeated over four strips for 128 rows per operand. In the first strip, thread $17 × 8=136$ copies the chunk containing the 6. Thread $2 × 8=16$ copies the chunk containing the 5 into a separate buffer.

**Why move a perfectly aligned chunk?** The [matrix load](#ch06:ldmatrix-x4) wants eight rows of eight BF16 values for one $8 × 8$ matrix. Consider the first chunk from rows 16–23. In plain storage each row starts 128 bytes after the previous one. That is exactly the repetition period of [32 shared memory banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks), each serving a four-byte word. Every chunk asks banks 0–3 for different words. A single pass could service all $8 × 16=128$ bytes if each chunk used a different group of four banks.

Leave the order within each chunk intact. Move the whole chunk to physical slot `chunk ^ (row % 8)` in its row. Here `^` is bitwise XOR. For logical chunk 0, rows 16–23 now use slots 0–7. In a fixed row XOR with a fixed key is reversible. Across the rows, fixing the chunk makes the row key recoverable too. This [Latin square](#ch06:xor-derivation) gives the writer eight distinct slots across a row and the reader eight distinct slots down a column.

``` {.python}
atom_swz = cute.make_composed_layout(
    cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
)
s_lay = cute.tile_to_shape(atom_swz, (128, 64), (0, 1))
```

Read the [swizzle parameters](#ch06:cute-swizzle) from the element offset `64*row + column`. The first 3 counts the bits needed to select eight chunk slots. The second 3 preserves the low bits that select one of eight values inside a chunk. The last 3 shifts the row key from bits 6–8 onto slot bits 3–5. The [composed layout](#ch06:compose) computes a physical offset from a logical coordinate. The [writer’s `partition_D(sA0)`](#src-cute-L478) computes destinations with that rule. The [reader’s `partition_S(sA0)`](#src-cute-L470) computes sources with it. `tile_to_shape` repeats the eight-row pattern sixteen times to cover all 128 rows.

``` {.python numpy="km_chunks"}
import numpy as np

r, k = np.indices((128, 64))
physical = 64*r + 8*((k // 8) ^ (r % 8)) + k % 8
logical = np.zeros_like(r)
logical[17, 3] = 6
storage = np.empty(logical.size, dtype=int)
storage[physical] = logical
assert np.array_equal(storage[physical], logical)
assert physical[17, 3] == 1099 and storage[1099] == 6
assert storage[17*64 + 3] == 0
print("First banks", (physical[16:24, 0] * 2 // 4) % 32)
```

Row 17 has key 1. Its first chunk moved to slot 1, so the 6 moved from offset 1,091 to 1,099. A plain read at 1,091 now gets the zero from logical column 11. That would also produce 14. Unlike an early overwrite, this error can happen even in a single buffer with every barrier in place.

:::: {#km-bank-test .checkpoint}
Can an efficient write hide a slow read?

Start with a buffer aligned to 128 bytes. Compare a write across row 17 and a read down chunk 0, first without XOR and then with it. Which access needs a different set of banks? Which bank actually supplies the 6 after the move?

::: solution
The row write covers all eight groups in both layouts. The column read goes from eight hits on one group to one hit per group. The 6 occupies bytes 2,198–2,199 in its A buffer, so its four-byte word is in bank `2198 // 4 % 32 = 5`. The entire 16-byte chunk spans banks 4–7. The [wavefront count](#ch06:vector-phases) depends on which words the instruction requests together.
:::
::::

## Step 9 · Find the 30 in a warp’s registers {#km-mma}

The A chunk containing the 6 now starts at byte 2,192, and the corresponding packed B chunk starts at byte 288 in its own buffer. Who takes them from there? In [`bf16_warp_mma_kernel`](#src-cute-L421), `LdMatrix8x8x16bOp(transpose=False, num_matrices=4)` selects a warp load for four $8 × 8$ matrices of 16-bit elements.

For each matrix **eight lanes supply row addresses**. Each 16-byte row becomes four pairs of BF16 values. Four lanes receive one pair each. Across eight rows, **all 32 lanes receive data**. The [PTX register layout for `ldmatrix`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix) repeats for each matrix. The whole load moves $4 × 8 × 8 × 2=512$ bytes.

| Operand | Row in that 8-row piece | Pair containing position 3 | Receiving lane |
|:---|---:|:---|---:|
| A | $17-16=1$ | Pair 1, positions 2 and 3 | $4 × 1+1=5$ |
| Packed B | $2-0=2$ | Pair 1, positions 2 and 3 | $4 × 2+1=9$ |

The 6 came from bank 5 and reached lane 5. Is the lane number just the bank number? Try position **11** of the same row. It is still pair 1 within its eight-value chunk. Logical chunk 1 moves to slot `1 ^ 1 = 0`, so the word comes from bank 1. Lane 5 receives the pair again. [Bank assignments](#gemm-swizzle) describe physical words. [Input fragment assignments](#ch05:input-fragments) describe which values the multiply expects in each lane’s registers.

**How can values in different lanes multiply?** The warp collectively issues a matrix multiply-accumulate (MMA). One `mma.sync.m16n8k16` updates 16 rows and eight columns with 16 terms per output. The warp needs $16 × 8=128$ FP32 accumulators, four per lane. To find which four, use the [PTX fragment map for this instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma).

``` {.python numpy="km_fragments"}
import numpy as np

lane = np.arange(32)[:, None]
reg = np.arange(4)[None, :]
row = lane // 4 + 8 * (reg // 2)
col = 2 * (lane % 4) + reg % 2
cells = row * 8 + col
assert np.array_equal(np.sort(cells.ravel()), np.arange(128))
assert np.argwhere(cells == 1 * 8 + 2).tolist() == [[5, 0]]
print("Lane 13", list(zip(row[13].tolist(), col[13].tolist())))
```

The matrix instruction covering our cell starts at row 16, column 0. Subtracting the origin gives local cell `(1,2)`. Row 1 selects lanes 4–7. Column 2 selects the first value of the second pair, lane 5, register `c0`.

:::: {#km-lane-test .checkpoint}
Move the dot product to a different lane

Select lane 13. Which four local cells belong to it? Translate them to the rectangle starting at row 16. If we move both nonzero values of A from row 17 to row 27, leaving B alone, where does 44 land?

::: solution
`divmod(13, 4)` gives row 3 and pair 1. The four cells are `(3,2)`, `(3,3)`, `(11,2)` and `(11,3)`. In the matrix these are rows 19 and 27, columns 2 and 3. The 44 at `C[27,2]` is in lane 13’s third register, `c2`. The [8 × 2 base tile](#ch02:lane-13) explains why each lane label appears again eight rows lower.
:::
::::

**Put lane 5 back in the block.** The kernel arranges eight warps using `cute.make_layout((4, 2, 1))`. In the first group of output rectangles the four warp rows vary fastest. Our rectangle has tile row 1 and tile column 0, so warp $1+4 × 0=1$ owns it. The 6 reaches thread $32+5=37$, the 5 reaches thread $32+9=41$, and thread 37 keeps the 30.

Read the rest of the [tiled MMA setup](#src-cute-L448) by following that thread. `thr_mma = tiled_mma.get_slice(tid)` selects its share. `tCrC` holds $128 × 128 / 256=64$ sums per thread across all the rectangles. The four registers we just mapped belong to one of its 16 fragments. The kernel initializes the entire collection **once**, before copying any tiles. Follow [the four updates for slot 0](#src-cute-L498).

``` {.python}
for kb in cutlass.range_constexpr(4):
    cute.copy(s2r_A, tAsA0[None, None, kb], tArA[None, None, kb])
    cute.copy(s2r_B, tBsB0[None, None, kb], tBrB[None, None, kb])
    cute.gemm(tiled_mma, tCrC, tCrA[None, None, kb], tCrB[None, None, kb], tCrC)
```

Why write `tArA` and read `tCrA`? `thr_s2r_A.retile(tCrA)` exposes the same registers in the order needed by the copy. B works the same way. The two appearances of `tCrC` give the destination and the old sums. Four updates of depth 16 consume one tile of depth 64. On the next trip the kernel selects the other shared slot and keeps `tCrC`. In the [store loop](#src-cute-L509), `thr_mma.partition_C(gC_cta)` supplies the output positions for those 64 sums.

::: {.lab-source file="labs/ch07/cute.py" lines="421-521" title="Step 9 · Follow one slot through the copy, register views, MMA and store"}
:::

Try `python3 labs/ch07/trace.py --k 128 --second 68`. Moving the 2 and 7 together by one position now selects pair 2. Look for `(6, 10, 5, 0)`. The two input lanes changed. The output lane and register stayed put.

## Step 10 · Read the complete Blackwell kernel {#km-blackwell}

Double the output width to 256. One CTA now owes $128 × 256=32{,}768$ FP32 sums, or 128 KiB. If its 128 threads kept them all in ordinary registers, **each thread would need 256 registers for sums alone**. This exceeds the [per-thread limit](#ch08:why). The Blackwell kernel uses dedicated [tensor memory (TMEM)](#ch08:tmem) for those sums. A `tcgen05.mma` instruction can read the two input tiles from shared memory through descriptors and update TMEM. The warp’s `ldmatrix` transfers from step 9 disappear from this path.

### Choose the cooperating blocks {#km-pair}

Follow the [branch in `compile_step`](#src-gemm-L91). Both variants use NVIDIA’s `DenseGemmKernel` in `labs/ch07/cute_blackwell_dense_gemm.py`.

``` {.python}
pair = step == "10b"
op = DenseGemmKernel(cutlass.Float32, pair, (256 if pair else 128, 256),
                     (2 if pair else 1, 1), use_tma_store=True)
```

The [constructor](#src-cute_blackwell_dense_gemm-L167) takes the requested FP32 accumulator type first. The tuples choose the output shape for one cooperating group and the arrangement of blocks in that group. The driver adds a batch dimension of length 1, so the inputs and destination arrive as $(M,K,1)$, $(N,K,1)$ and $(M,N,1)$. The caller supplies the current CUDA stream to order the work.

| | 10a | 10b |
|:---|:---|:---|
| Output per group | $128 × 256$ | $256 × 256$ |
| Blocks per group | 1 | 2 along the rows |
| Groups on the 512 probe | $4 × 2=8$ | $2 × 2=4$ |
| Blocks launched | 8 | 8 |

Why pair the blocks? For the same 256 output rows and 256 columns, two independent blocks each need all 256 packed B rows. Each stages $128 × 64 × 2=16$ KiB of A and $256 × 64 × 2=32$ KiB of B. The two blocks together stage 96 KiB per trip. In [the paired version](#ch08:cta-pair), each contributes 16 KiB of A and 16 KiB of B, 64 KiB together. Both versions perform every term of each dot product. They differ in how they share B.

### From the host call to the first copy {#km-launch}

Open [`DenseGemmKernel.__call__`](#src-cute_blackwell_dense_gemm-L324). Read the data types and strides first. The destination `c` sets `self.c_dtype` to FP32. [`_setup_attributes`](#src-cute_blackwell_dense_gemm-L218) groups four depth-16 BF16 instructions per trip. This is the source of the depth 64 we used in NumPy. [`_compute_stages`](#src-cute_blackwell_dense_gemm-L1121) budgets shared memory for input pairs, output staging and barriers. The number of slots depends on those allocations. We can no longer assume exactly two.

The [Tensor Memory Accelerator (TMA)](#ch07:tma) can move a multidimensional tile given its description and coordinates. The host sets up `tma_atom_a`, `tma_atom_b` and `tma_atom_c` for two loads and a store. Look at [`num_tma_load_bytes`](#src-cute_blackwell_dense_gemm-L414). It counts the bytes whose arrival will complete an input stage. For 10b multiply the per-block 32 KiB by two. The leader must wait for 65,536 bytes, even though one block’s share fits in half that space.

[`self.kernel(...).launch`](#src-cute_blackwell_dense_gemm-L432) takes those descriptions, the computed grid, 128 threads per block, the cluster shape and the stream. Enter the [device kernel](#src-cute_blackwell_dense_gemm-L455). For 10b the first two blocks have `bidx` values 0 and 1. Integer division by two gives both the same output tile. Remainder zero selects block 0 as leader.

Three pieces of setup give the main loop its state.

1. [Create the pipelines](#src-cute_blackwell_dense_gemm-L533). `ab_producer` and `ab_consumer` track the reusable shared slots. `acc_pipeline` tracks whether the final sums are ready. An empty input slot and a completed output answer different questions.
2. [Partition the tensors](#src-cute_blackwell_dense_gemm-L622). `local_tile` selects the dimensions each operand needs. A has M and K, packed B has N and K, and C has M and N. `k_tile_cnt` counts the eight trips. `tma_partition` pairs global views `tAgA`, `tBgB` with shared destinations `tAsA`, `tBsB`. The MMA sees those shared buffers through `tCrA` and `tCrB`.
3. [Bind the accumulator](#src-cute_blackwell_dense_gemm-L684). `tCtAcc_fake` supplies a layout. After allocation and the wait for its pointer, `cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)` gives `tCtAcc` real storage. The 30 will live there.

### Keep one sum across eight releases {#km-handoff}

In the [prologue](#src-cute_blackwell_dense_gemm-L714), warp 0 starts loading `min(num_ab_stage - 2, k_tile_cnt)` tile pairs. `acquire_and_advance()` returns a producer handle. Both copies target its `index` and report arrivals to its `barrier`. During the [main loop](#src-cute_blackwell_dense_gemm-L749) the producer starts any remaining copies. Its `count` selects a new global tile while its `index` can return to a previously used shared slot.

On the leader, [`ab_consumer.wait_and_advance(...)`](#src-cute_blackwell_dense_gemm-L774) obtains the slot whose data is ready. The earlier `try_wait()` checks readiness ahead of time. If the data has yet to arrive, this later wait still has to finish. The code below follows the four inner updates. Keep one finger on `consumer_handle.index` and another on `kblk_idx`.

``` {.python}
for kblk_idx in cutlass.range(num_kblks, unroll_full=True):
    kblk_crd = (None, None, kblk_idx, consumer_handle.index)
    cute.gemm(tiled_mma, tCtAcc, tCrA[kblk_crd], tCrB[kblk_crd], tCtAcc)
    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
consumer_handle.release()
```

The index stays fixed for four multiplies. The first starts the sum. The [`ACCUMULATE` flag](#ch08:tcgen05) tells every later multiply to include the previous contents of `tCtAcc`. When `kblk_idx` returns to zero in the second tile, the **fifth** multiply adds 14 to 30. Calling `release()` arranges for the [input slot to become reusable](#mma-stage-release) once the asynchronous multiply has finished consuming it. Nothing here clears `tCtAcc`.

``` {.python numpy="km_updates"}
import numpy as np

a = np.zeros(512, dtype=int)
b = np.zeros_like(a)
a[[3, 67]], b[[3, 67]] = [6, 2], [5, 7]
parts = (a * b).reshape(8, 4, 16).sum(axis=2)
kept = np.cumsum(parts).reshape(8, 4)
restarted = np.cumsum(parts, axis=1)
assert kept[0].tolist() == [30, 30, 30, 30]
assert kept[1, 0] == kept[-1, -1] == a @ b == 44
assert restarted[:, -1].tolist() == [30, 14, 0, 0, 0, 0, 0, 0]
print("After each tile", kept[:, -1], restarted[:, -1])
```

The first two axes are tile and multiply within the tile. Compare the last column with `python3 labs/ch07/trace.py --k 128` and then with the full trace. A reset at every tile leaves 14 at length 128 and **zero** at 512. That distinguishes the reset from losing just the 6, which gave 14 at length 512.

::: {.lab-source file="labs/ch07/cute_blackwell_dense_gemm.py" lines="455-840" title="Steps 10a and 10b · Follow both pipelines through DenseGemmKernel.kernel"}
:::

### Get the 44 back to Python {#km-store}

After **eight** input releases on the probe, the leader calls [`acc_pipeline.producer_commit`](#src-cute_blackwell_dense_gemm-L800) **once**. `acc_pipeline.consumer_wait` gates the epilogue, the code that converts and writes the completed result. Giving up the allocation permit leaves the data intact for this final read.

Follow one [output subtile](#src-cute_blackwell_dense_gemm-L1012) through `epilogue_tma_store`. `tTR_tAcc_mn` selects its TMEM source. The copy to `tTR_rAcc` brings the sums into registers. The conversion keeps FP32 and the default `epilogue_op` leaves each value unchanged. `tRS_rC` supplies the copy to shared memory. The [proxy fence and block barrier](#ch03:rules-by-direction) make the threads’ writes visible to the TMA store. Warp 0 issues it to `bSG_gC`. The store pipeline manages reuse of this output buffer and `producer_tail()` drains the stores.

::: {.lab-source file="labs/ch07/cute_blackwell_dense_gemm.py" lines="940-1050" title="Read one output subtile, convert it and issue the TMA store"}
:::

[Back in the kernel](#src-cute_blackwell_dense_gemm-L832), the block synchronizes, frees TMEM and finishes the input pipeline. The destination is still the `c` the Python caller allocated. We can now check that the final store wrote 44 and all 262,143 zeros.

## Check the whole matrix before timing it {#km-check}

On a B300 with the [lab environment](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs#gpu-setup), keep all three Python files together. Start with the exact input, then time the dense problem.

``` {.bash}
python3 labs/ch07/gemm.py --probe
python3 labs/ch07/gemm.py --size 2048 --bench
```

At [the check in `main`](#src-gemm-L155), `c.fill_(float("nan"))` makes an unwritten zero visible. A cleared buffer would let a kernel that wrote just one number pass the sparse probe. `run()` issues the compiled call. `torch.testing.assert_close` compares **every cell** with `af @ bf`. The probe requires exact equality. A dense input also tests rounding, since 44 alone would survive an accidental BF16 output conversion.

For the dense run the driver samples with seed 7, scales by 0.1 and rounds the inputs once to BF16. It compares to PyTorch using FP32 expansions with matmul precision `"highest"`, absolute tolerance 0.001 and zero relative tolerance. The [recorded B300 run](#gemm-results) used PyTorch `2.11.0+cu130` and CUTLASS DSL 4.9.0. All eleven calls passed the probe and dense checks.

| Step | Median µs at 2,048 | Step | Median µs at 2,048 |
|:---|---:|:---|---:|
| 1 · Down columns | 30,169.41 | 7 · Warp quadrants | 654.78 |
| 2 · Across rows | 2,497.82 | 8 · Two slots | 879.26 |
| 3 · Shared tiles | 1,645.34 | 9 · Warp MMA | 105.22 |
| 4 · Eight rows | 1,109.92 | 10a · One block | 27.71 |
| 5 · Eight by eight | 574.30 | 10b · Paired blocks | 24.48 |
| 6 · Vector copies | 466.69 | | |

[`measure`](#src-gemm-L104) warms up three times and takes the median of nine [CUDA event intervals](#ch11:measure), one call per interval. Output stores count. Compilation, packing B, reference computation and comparison are outside the timer. Successive samples can reuse cached data. For step 10b, counting a multiply-add as two operations gives $2 × 2048^3$ operations in 24.48 µs, about 702 TFLOP/s.

**Which change would you keep?** Among the FP32 scalar kernels, step 6 wins on this measurement. Step 7 also changed the thread count and copies. Step 8 gave up the shared transpose. To isolate double buffering, time one and two slots with the same copy width, layout and output mapping. For the BF16 kernels, pairing blocks reduced staged input bytes from 96 to 64 KiB, yet throughput rose by only $27.71/24.48≈1.13$ times. Staging accounts for just part of the timed work.

:::: {#km-cost-test .checkpoint}
Can a faster multiply make a slower layer?

Suppose a new input layout requires 5 µs of extra packing **only** for the 24.48 µs version. Assume the calls run in sequence. Does it beat 27.71 µs for one projection? What if two projections share that packed matrix?

::: solution
One call costs $5+24.48=29.48$ µs. Two cost $5+2 × 24.48=53.96$ µs, compared with $2 × 27.71=55.42$ µs. The 5 µs is a hypothetical cost. In the actual comparison both Blackwell calls receive B already packed. When packing depends on a new activation, check how often it really can be shared.
:::
::::

One last change turns this projection into an attention score. Imagine the 44 is the score of key 2. A different column might contain a larger score and change how much of value 2 we should use. A dot product finishes when its last feature arrives. A softmax weight can still change when the next **key** arrives. We will carry that changing weight through [FlashAttention-4](#kernel-fa4).
