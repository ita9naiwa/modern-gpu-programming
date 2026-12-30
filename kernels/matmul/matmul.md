# Matmul (GEMM) {#kernel-matmul}

::: chapterlead
A projection returns 14 instead of 44 at `C[17,2]`. Only the second product appears in the result. Where did the kernel lose the first 30?
:::

## Plant two products in a projection {#km-probe}

The projection is a general matrix multiplication (GEMM), `C = A @ B`. Each output is a dot product between a [normalized](#kernel-rmsnorm) token row and a column of weights.

With shapes $M × K$ and $K × N$, row 17 of A and column 2 of B determine one output.

$$C[17,2]=\sum_{k=0}^{K-1} A[17,k]\,B[k,2].$$

Start with two $512 × 512$ zero matrices. At $k=3$, put 6 in `A[17,3]` and 5 in `B[3,2]`. At $k=67$, put 2 in `A[17,67]` and 7 in `B[67,2]`. Only `C[17,2]` can be nonzero.

| Tile | Positions along K | Added to `C[17,2]` | Running sum |
|---:|:---|---:|---:|
| 0 | 0–63 | $6 × 5=30$ | 30 |
| 1 | 64–127 | $2 × 7=14$ | 44 |
| 2–7 | 128–511 | 0 each | 44 |

The accumulator must outlive the inputs that produced 30. Track where it lives as the kernel moves from per-thread sums to warp fragments and finally Blackwell tensor memory.

The [CuTe Python driver](#km-check) tests data reuse in steps 1–8, warp MMA in step 9 and two Blackwell variants in step 10. To skip ahead, follow the [host call](#km-program) into [the Blackwell kernel](#km-blackwell). Run the CPU trace from the directory containing `kernels/`.

``` {.bash}
python3 kernels/matmul/trace.py
```

### Follow the program from its entry point {#km-program}

On a B300, `python3 kernels/matmul/gemm.py --steps 10b --probe` selects just the final version. On a CPU you can read the same call in the files below and use the trace for the arithmetic.

| Open this file in `kernels/matmul/` | What to follow |
|:---|:---|
| [`gemm.py`](#src-gemm-L131) | `main` makes inputs, chooses a step, gets a callable from [`compile_step`](#src-gemm-L79), runs it and checks `c`. |
| [`ladder.py`](#src-ladder-L42) | The [`LAUNCH` table](#src-gemm-L70) selects these kernels for steps 1–6, 8 and 9. Step 7 is [`warp_tile`](#src-gemm-L26) in `gemm.py`. |
| [`cute_blackwell_dense_gemm.py`](#src-cute_blackwell_dense_gemm-L114) | Steps 10a and 10b configure the same class. Follow `DenseGemmKernel.__call__` to `kernel`, then `epilogue_tma_store`. |

In step 10b, [`inputs(512, True)`](#src-gemm-L119) stores the four integers exactly in BF16. The driver packs each column of `b` into a contiguous row of `bnk`.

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

`from_dlpack` gives CuTe a view of each PyTorch tensor. [`cute.compile`](#ch03:pipeline) specializes the operation for these arguments.

In step 1, [`@cute.jit`](#ch01:jit-launch) marks the grid launcher `launch_naive`. Each thread runs the `@cute.kernel` function `sgemm_naive_kernel`.

::: {.lab-source file="kernels/matmul/gemm.py" lines="70-101" title="Select an operation, adapt the tensor views and compile the call"}
:::

:::: {#km-dot-test .checkpoint}
Can a tile boundary change the answer?

Move the 2 and the 7 together to position 63. Try depths 32, 64 and 128. How many tiles make a nonzero contribution? Now leave the 2 at 67 and move just the 7 to 63. Could a wider tile bring the 14 back?

::: solution
Depth 32 splits the products across tiles 0 and 1. Depths 64 and 128 put both in tile 0. All give 44. Moving only the 7 breaks the $k$ match and leaves 30 at every depth.
:::
::::

## Steps 1 and 2 · Which direction should a warp read? {#km-warp}

At fixed K, varying the row across lanes makes them stride through A and share one B value. Varying the column instead broadcasts A and reads adjacent B values. For aligned FP32, that changes the scattered operand from 32 sectors to four and makes stores contiguous.

Give a single thread one dot product. This excerpt from [`sgemm_naive_kernel`](#src-ladder-L42) is the part that stays the same in both steps.

``` {.python}
acc = cutlass.Float32(0.0)
for k in range(K):
    acc = acc + mA[row, k] * mB[k, col]
mC[row, col] = acc
```

`acc` is the **accumulator**, the value retained for the next addition. `mA`, `mB` and `mC` are [CuTe tensors](#ch05:tensor).

A [block](#ch01:sm-warp-simt), also called a CTA, contains threads that can share data and wait for one another. These first two launchers choose `block=(32, 32, 1)`, enough threads for a $32 × 32$ output square.

| Assignment | Row and column | Warp | Lane | Thread |
|:---|:---|---:|---:|---:|
| Step 1 | `row = tx`, `col = ty` | 2 | 17 | $32 × 2 + 17 = 81$ |
| Step 2 | `row = ty`, `col = tx` | 17 | 2 | $32 × 17 + 2 = 546$ |

::: {.lab-source file="kernels/matmul/ladder.py" lines="42-65" title="Step 1 · Map x to a row in the kernel and its launch"}
:::

::: {.lab-source file="kernels/matmul/ladder.py" lines="71-94" title="Step 2 · Map x to a column and swap the grid axes"}
:::

At $k=3$ in step 1, warp 2 lane 17 fetches the 6 between `A[16,3]` and `A[18,3]` in lane order. Each lane needs a distinct [32-byte sector](#ch02:transactions) for A. All 32 read `B[3,2]` from one sector.

In [step 2](#src-ladder-L71) the warp reads in the other direction. All lanes in warp 17 want the 6. For B they ask for `B[3,0:32]`. An aligned sector holds $32/4=8$ floats, so four cover the whole row segment. This grouping of nearby requests is [coalescing](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory).

| Warp | A load | B load | Final C store |
|:---|:---|:---|:---|
| Step 1, warp 2 | 32 sectors, one per row | Word 1,538 in sector 192 | 32 sectors, one per row |
| Step 2, warp 17 | Word 8,707 in sector 1,088 | Words 1,536–1,567 in sectors 192–195 | Words 8,704–8,735 in sectors 1,088–1,091 |

## Step 3 · Share the 5 across 32 rows {#km-block}

For K depth 32, a block loads two $32 × 32$ FP32 tiles into 8 KiB of shared memory. Thread 546 computes `C[17,2]` using inputs fetched by other warps. Synchronize once before reading and again before reusing the buffers.

For 32 K positions, a $32 × 32$ block needs two $32 × 32$ input tiles in [shared memory](#ch06:intuition), or $2 × 32 × 32 × 4=8{,}192$ bytes. Each of 1,024 threads [loads one A and one B](#src-ladder-L113).

``` {.python}
for bk in range(0, K, 32):
    sA[ty, tx] = mA[row, bk + tx]
    sB[ty, tx] = mB[bk + ty, col]
    arch.sync_threads()
    for k in cutlass.range_constexpr(32):
        acc = acc + sA[ty, k] * sB[k, tx]
    arch.sync_threads()
```

`bk` is the first global feature of this tile. `k` now counts positions **inside** it.

| Value needed by thread 546 | Writer’s `(ty, tx)` | Writer | Who can reuse it? |
|:---|:---|---:|:---|
| `sA[17,3] = 6` | `(17,3)` | 547 | All 32 output columns of row 17 |
| `sB[3,2] = 5` | `(3,2)` | 98 | All 32 output rows of column 2 |

Thread 546 loaded two zeros, `A[17,2]` and `B[17,2]`. The first [block barrier](#ch04:step3) makes thread 98’s write in warp 3 visible to thread 546 in warp 17. The second protects slow readers from the next tile.

::: {.lab-source file="kernels/matmul/ladder.py" lines="100-130" title="Step 3 · Allocate the two squares and protect the readers on both sides"}
:::

The block now fetches each input once per tile. Inside the block each additional output still requires its own pair of shared reads per term.

## Steps 4 and 5 · Get more products from each shared read {#km-registers}

Step 4 reuses a B value across eight rows. Step 5 forms an outer product of eight A and eight B values at each K position, updating 64 live sums. Extra reuse pays only while the register footprint leaves enough parallel work on the SM.

**Step 4 gives the thread a column of eight answers.** At one position along K [read one B value](#src-ladder-L161) into `b_val`, then multiply it by eight A values. Keep eight running sums in `res`. These are private [register tiles](#ch04:step4-5).

::: {.lab-source file="kernels/matmul/ladder.py" lines="136-177" title="Step 4 · Load b_val once for eight entries of res"}
:::

**Step 5 uses both directions.** Give a thread eight rows and eight columns. At one `dot`, [load eight A values](#src-ladder-L211) into `regM` and eight B values into `regN`.

``` {.python}
for i in cutlass.range_constexpr(8):
    for j in cutlass.range_constexpr(8):
        acc[i, j] = acc[i, j] + regM[i] * regN[j]
```

Would this thread use the 6 again if a neighboring output needed it? Turn on row 16 and column 1. For rows 16–17 and columns 1–2, each active feature supplies a column from A and a row from B.

$$
\begin{aligned}
k=3 &\quad
\begin{pmatrix}1\\6\end{pmatrix}
\begin{pmatrix}3&5\end{pmatrix}
=\begin{pmatrix}3&5\\18&30\end{pmatrix} \\
k=67 &\quad
\begin{pmatrix}-2\\2\end{pmatrix}
\begin{pmatrix}-1&7\end{pmatrix}
=\begin{pmatrix}2&-14\\-2&14\end{pmatrix}
\end{aligned}
$$

::: {.lab-source file="kernels/matmul/ladder.py" lines="183-233" title="Step 5 · Fill the two vectors and update the 8 × 8 register tile"}
:::

Reset the neighbors to zero. Keeping 64 sums plus inputs and addresses can limit [resident blocks per SM](#ch01:occupancy-b300).

## Steps 6 and 7 · Separate the copy from the result {#km-copies}

At depth eight, 256 threads share 1,024 A values, four FP32 values per aligned vector load. Shared memory decouples those contiguous copies from the result layout. In step 7 four warps each take a $64 × 64$ quadrant, giving 128 outputs per lane.

Four adjacent FP32 values occupy $4 × 4=16$ bytes, or 128 bits. With an aligned starting address, step 6 asks CuTe for a [128-bit copy](#ch02:vector).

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

The [atom](#src-ladder-L256) describes one copy. The two [thread and value layouts](#ch05:tv) say **where the threads start** and **what each one takes**. The second axis varies fastest in both.

Find the tile before assigning the thread. [`zipped_divide`](#ch05:tile-slicing) splits a tensor index into a position inside one tile and a pair of tile numbers.

``` {.python}
gA_tiles = cute.zipped_divide(mA, (128, 8))
gA_k = gA_tiles[(None, None), (by, kt)]
cute.copy(atom128, tcA.partition_S(gA_k), rA_vec)
for c in cutlass.range_constexpr(4):
    sA[a_col4 + c, a_row] = rA_vec[c]
```

`partition_S` picks the source positions for this thread. Selecting a view moves no data. [`cute.copy`](#src-ladder-L285) does.

::: {.lab-source file="kernels/matmul/ladder.py" lines="239-314" title="Step 6 · Find thread 34’s copy and thread 32’s read of offset 401"}
:::

In [`warp_tile`](#src-gemm-L33) four adjacent lanes share eight rows. Each takes four consecutive columns, covering 16 columns together, then repeats in the next strip of 16.

``` {.text}
warp 0, lane 8              strip 0    strip 1    strip 2    strip 3
local j                     0–3        4–7        8–11       12–15
column = 16*(j//4) + j%4    0–3       16–19      32–35      48–51
```

::: {.lab-source file="kernels/matmul/gemm.py" lines="26-67" title="Step 7 · Find both uses of the strip index in warp_tile"}
:::

Four warps mean 128 threads. Each now copies eight scalar values per operand. [Warp tiling](#ch04:step7) changed the copies and doubled the sums per thread.

## Step 8 · When may we overwrite the 6? {#km-pipeline}

With two buffers and one committed copy group per tile, the consumer can leave the newest group in flight while reading the previous one. During drain, wait for the newest group too. Do not let a producer overwrite the 6 until every consumer has finished reading its slot.

So far we load a tile, wait for it, compute and wait again before refilling it. Can we fetch the next tile while multiplying the current one? Reserve **two slots**, each holding $128 × 8$ values of A and $8 × 128$ of B. Each pair costs 8 KiB in FP32. Two slots cost 16 KiB.

The copy now uses `cpasync.CopyG2SOp()`. It asks for an [asynchronous transfer](#ch04:step8) from global to shared memory.

First [issue both copies](#src-ladder-L363) for tile 0 and commit them as a group per thread. In each iteration, launch the next pair into the opposite slot if another tile exists.

| Compute tile | Start copying | Read from | `wait_group` | Running sum after the read and multiply |
|---:|:---|:---|---:|---:|
| 0 | 1 into slot 1 | Slot 0 | 1 | 30 |
| 1 | 2 into slot 0 | Slot 1 | 1 | 30 |
| 7 | 8 into slot 0 | Slot 1 | 1 | 30 |
| 8 | 9 into slot 1 | Slot 0 | 1 | 44 |
| 63 | Nothing | Slot 1 | 0 | 44 |

Why can [the wait argument](#src-ladder-L377) be 1? Each thread has committed the copies in order. [Waiting with 1](#async-wait-groups) permits only its newest group to be outstanding. All older groups must be done. The threads meet at a block barrier so each can read what its neighbors copied. On the last trip the newest group is exactly the one we need, so we wait with 0. The second barrier after the multiplies prevents a fast thread from refilling a slot still being read.

::: {.lab-source file="kernels/matmul/ladder.py" lines="320-414" title="Step 8 · Trace the initial commit, alternate slots and drain the last copy"}
:::

**Reproduce the 14.** Suppose thread 32 in warp 1 has read the 6. It still needs the 5 from `sB0[3,2]`, at offset $3 × 128 + 2=386$. Thread 96 in warp 3 copies that part of B. Without the second barrier, warp 3 could refill slot 0 with tile 2 before warp 1 reads the 5.

| When thread 32 reads offset 386 | Value in `sB0[3,2]` | Final sum |
|:---|:---|:---|
| Before the refill | `B[3,2] = 5` | $6 × 5+14=44$ |
| After the refill | `B[16+3,2] = 0` | $6 × 0+14=14$ |

This is one possible [order of reads and writes](#gemm-pipeline) in broken code. A GPU race can give other outcomes too.

:::: {#km-slot-test .checkpoint}
Will the 2 land in the same slot as the 6?

For a depth of eight, compute the tile number, slot number and position inside the tile for $k=67$. Repeat with depth 64 and the same two-slot schedule.

::: solution
At depth eight, `divmod(67, 8)` gives `(8, 3)`. Tile 8 uses slot 0, just like tile 0. At depth 64 the result is `(1, 3)`, so the second pair uses slot 1. Only the local position 3 stayed the same. This is the change in the next kernel.
:::
::::

## Step 9 · Place a tile where the matrix load can read it {#km-address}

Step 9 loads BF16 and accumulates in FP32. Pack B as `b.T.contiguous()` so both operands run along K. A 64-element row spans 128 bytes, repeating the same bank pattern.

The [swizzle](#ch06:cute-swizzle) moves whole eight-value chunks by XOR with the low three row bits. At row 17, column 3, the 6 moves from element 1,091 to 1,099. Both the copy destination and matrix-load source must use that offset.

A warp’s [Tensor Core](#ch04:step9) instruction expects specific registers in each lane.

The kernel chooses 64 features per trip. A row takes $64 × 2=128$ bytes. A [16-byte copy](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async) carries eight BF16 values.

The [matrix load](#ch06:ldmatrix-x4) wants eight rows of eight BF16 values for one $8 × 8$ matrix. In plain storage each row starts 128 bytes after the previous one. That is exactly the repetition period of [32 shared memory banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks), each serving a four-byte word.

Move each intact chunk to slot `chunk ^ (row % 8)`. For chunk 0, rows 16–23 use slots 0–7. XOR is reversible in either operand, so the [Latin square](#ch06:xor-derivation) gives eight distinct slots along each row and column.

``` {.python}
atom_swz = cute.make_composed_layout(
    cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
)
s_lay = cute.tile_to_shape(atom_swz, (128, 64), (0, 1))
```

Read the [swizzle parameters](#ch06:cute-swizzle) from the element offset `64*row + column`. The first 3 counts the bits needed to select eight chunk slots. The second 3 preserves the low bits that select one of eight values inside a chunk. The last 3 shifts the row key from bits 6–8 onto slot bits 3–5. The [composed layout](#ch06:compose) computes a physical offset from a logical coordinate. The [writer’s `partition_D(sA0)`](#src-ladder-L478) computes destinations with that rule. The [reader’s `partition_S(sA0)`](#src-ladder-L470) computes sources with it.

| Logical column | Chunk → slot | Physical offset in BF16 elements | Value |
|---:|:---|:---|---:|
| 3 | `0 ^ 1 = 1` | $1{,}088 + 8 × 1 + 3=1{,}099$ | 6 |
| 11 | `1 ^ 1 = 0` | $1{,}088 + 8 × 0 + 3=1{,}091$ | 0 |

:::: {#km-bank-test .checkpoint}
Can an efficient write hide a slow read?

Start with a buffer aligned to 128 bytes. Compare a write across row 17 and a read down chunk 0, first without XOR and then with it. Which access needs a different set of banks? Which bank actually supplies the 6 after the move?

::: solution
The row write covers all eight groups in both layouts. The column read goes from eight hits on one group to one hit per group. The 6 occupies bytes 2,198–2,199 in its A buffer, so its four-byte word is in bank `2198 // 4 % 32 = 5`. The entire 16-byte chunk spans banks 4–7. The [wavefront count](#ch06:vector-phases) depends on which words the instruction requests together.
:::
::::

## Step 9 · Find the 30 in a warp’s registers {#km-mma}

The A chunk containing the 6 starts at byte $2 × (1{,}088+8)=2{,}192$. In packed B, row 2 has key 2, so the chunk containing the 5 starts at byte $2 × (2 × 64+2 × 8)=288$ in its own buffer. Who takes them from there? In [`bf16_warp_mma_kernel`](#src-ladder-L421), `LdMatrix8x8x16bOp(transpose=False, num_matrices=4)` selects a warp load for four $8 × 8$ matrices of 16-bit elements.

For each matrix **eight lanes supply row addresses**. Each 16-byte row becomes four pairs of BF16 values. Four lanes receive one pair each. Across eight rows, **all 32 lanes receive data**. The [PTX register layout for `ldmatrix`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix) repeats for each matrix.

| Operand | Row in that 8-row piece | Pair containing position 3 | Receiving lane |
|:---|---:|:---|---:|
| A | $17-16=1$ | Pair 1, positions 2 and 3 | $4 × 1+1=5$ |
| Packed B | $2-0=2$ | Pair 1, positions 2 and 3 | $4 × 2+1=9$ |

Bank 5 and lane 5 coincide for the 6. At position **11**, pair 1 still goes to lane 5, but chunk 1 moves to slot `1 ^ 1 = 0`, in bank 1. The [bank map](#gemm-swizzle) locates words and the [fragment map](#ch05:input-fragments) assigns registers.

The warp issues `mma.sync.m16n8k16` collectively. This matrix multiply-accumulate (MMA) adds 16 terms to each of $16 × 8=128$ FP32 accumulators. The [PTX fragment map for this instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) assigns four to each lane.

Divide the lane number by four. The quotient gives the first row and the remainder selects a pair of adjacent columns.

:::: {#km-lane-test .checkpoint}
Move the dot product to a different lane

Select lane 13. Which four local cells belong to it? Translate them to the rectangle starting at row 16. If we move both nonzero values of A from row 17 to row 27, leaving B alone, where does 44 land?

::: solution
`divmod(13, 4)` gives row 3 and pair 1. The four cells are `(3,2)`, `(3,3)`, `(11,2)` and `(11,3)`. In the matrix these are rows 19 and 27, columns 2 and 3. The 44 at `C[27,2]` is in lane 13’s third register, `c2`. The [8 × 2 base tile](#ch02:lane-13) explains why each lane label appears again eight rows lower.
:::
::::

Read the rest of the [tiled MMA setup](#src-ladder-L448) by following that thread. `thr_mma = tiled_mma.get_slice(tid)` selects its share. `tCrC` holds $128 × 128 / 256=64$ sums per thread across all the rectangles. The four registers we just mapped belong to one of its 16 fragments. The kernel initializes the entire collection **once**, before copying any tiles. Follow [the four updates for slot 0](#src-ladder-L498).

``` {.python}
for kb in cutlass.range_constexpr(4):
    cute.copy(s2r_A, tAsA0[None, None, kb], tArA[None, None, kb])
    cute.copy(s2r_B, tBsB0[None, None, kb], tBrB[None, None, kb])
    cute.gemm(tiled_mma, tCrC, tCrA[None, None, kb], tCrB[None, None, kb], tCrC)
```

`thr_s2r_A.retile(tCrA)` exposes the same registers in the order needed by the copy. B works the same way. The two appearances of `tCrC` give the destination and the old sums. Four updates of depth 16 consume one tile of depth 64. On the next trip the kernel selects the other shared slot and keeps `tCrC`. In the [store loop](#src-ladder-L509), `thr_mma.partition_C(gC_cta)` supplies the output positions for those 64 sums.

::: {.lab-source file="kernels/matmul/ladder.py" lines="421-521" title="Step 9 · Follow one slot through the copy, register views, MMA and store"}
:::

Try `python3 kernels/matmul/trace.py --k 128 --second 68`. Moving the 2 and 7 together by one position now selects pair 2.

## Step 10 · Read the complete Blackwell kernel {#km-blackwell}

A $128 × 256$ FP32 result would consume 256 registers per thread across 128 threads. Blackwell keeps it in [TMEM](#ch08:tmem). The matrix engine reads shared inputs by descriptor. Initialize the sum once, accumulate across K tiles and wait for completion before the epilogue reads it.

Step 10b pairs CTAs to share B. For a $256 × 256$ result this reduces input staging per K step from 96 to 64 KiB. The shared inputs can be released before the epilogue finishes consuming the accumulator.

A $128 × 256$ tile holds 32,768 FP32 sums (128 KiB). Across 128 threads that would require 256 registers each, exceeding the [per-thread limit](#ch08:why). Blackwell’s `tcgen05.mma` uses descriptors to read shared memory directly and accumulates in [tensor memory (TMEM)](#ch08:tmem), eliminating step 9’s `ldmatrix` transfers.

### Choose the cooperating blocks {#km-pair}

Follow the [branch in `compile_step`](#src-gemm-L91). Both variants use NVIDIA’s `DenseGemmKernel` in `kernels/matmul/cute_blackwell_dense_gemm.py`.

``` {.python}
pair = step == "10b"
op = DenseGemmKernel(cutlass.Float32, pair, (256 if pair else 128, 256),
                     (2 if pair else 1, 1), use_tma_store=True)
```

The [constructor](#src-cute_blackwell_dense_gemm-L167) takes the requested FP32 accumulator type first. The tuples choose the output shape for one cooperating group and the arrangement of blocks in that group.

| | 10a | 10b |
|:---|:---|:---|
| Output per group | $128 × 256$ | $256 × 256$ |
| Blocks per group | 1 | 2 along the rows |
| Groups on the 512 probe | $4 × 2=8$ | $2 × 2=4$ |
| Blocks launched | 8 | 8 |

For 256 × 256 outputs, independent blocks each stage $128 × 64 × 2=16$ KiB of A and $256 × 64 × 2=32$ KiB of B, totaling 96 KiB per trip. [Paired blocks](#ch08:cta-pair) share B, each staging 16 KiB of each operand for 64 KiB total.

### From the host call to the first copy {#km-launch}

Open [`DenseGemmKernel.__call__`](#src-cute_blackwell_dense_gemm-L324). Read the data types and strides first. The destination `c` sets `self.c_dtype` to FP32. [`_setup_attributes`](#src-cute_blackwell_dense_gemm-L218) groups four depth-16 BF16 instructions per trip. That gives the [tile depth](#km-probe) of $4 × 16=64$. [`_compute_stages`](#src-cute_blackwell_dense_gemm-L1121) budgets shared memory for input pairs, output staging and barriers.

The [Tensor Memory Accelerator (TMA)](#ch07:tma) can move a multidimensional tile given its description and coordinates. The host sets up `tma_atom_a`, `tma_atom_b` and `tma_atom_c` for two loads and a store. Look at [`num_tma_load_bytes`](#src-cute_blackwell_dense_gemm-L414). It counts the bytes whose arrival will complete an input stage. For 10b multiply the per-block 32 KiB by two. The leader must wait for 65,536 bytes, even though one block’s share fits in half that space.

[`self.kernel(...).launch`](#src-cute_blackwell_dense_gemm-L432) takes those descriptions, the computed grid, 128 threads per block, the cluster shape and the stream. Enter the [device kernel](#src-cute_blackwell_dense_gemm-L455). For 10b the first two blocks have `bidx` values 0 and 1. Integer division by two gives both the same output tile. Remainder zero selects block 0 as leader.

Three pieces of setup give the main loop its state.

1. [Create the pipelines](#src-cute_blackwell_dense_gemm-L533). `ab_producer` and `ab_consumer` track the reusable shared slots. `acc_pipeline` tracks whether the final sums are ready. An empty input slot and a completed output answer different questions.
2. [Partition the tensors](#src-cute_blackwell_dense_gemm-L622). `local_tile` selects the dimensions each operand needs. A has M and K, packed B has N and K, and C has M and N. `k_tile_cnt` counts the eight trips. `tma_partition` pairs global views `tAgA`, `tBgB` with shared destinations `tAsA`, `tBsB`. The MMA sees those shared buffers through `tCrA` and `tCrB`.
3. [Bind the accumulator](#src-cute_blackwell_dense_gemm-L684). `tCtAcc_fake` supplies a layout. After allocation and the wait for its pointer, `cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)` gives `tCtAcc` real storage. The 30 will live there.

### Keep one sum across eight releases {#km-handoff}

In the [prologue](#src-cute_blackwell_dense_gemm-L714), warp 0 starts loading `min(num_ab_stage - 2, k_tile_cnt)` tile pairs. `acquire_and_advance()` returns a producer handle. Both copies target its `index` and report arrivals to its `barrier`. During the [main loop](#src-cute_blackwell_dense_gemm-L749) the producer starts any remaining copies.

On the leader, [`ab_consumer.wait_and_advance(...)`](#src-cute_blackwell_dense_gemm-L774) obtains the slot whose data is ready. The earlier `try_wait()` checks readiness ahead of time.

``` {.python}
for kblk_idx in cutlass.range(num_kblks, unroll_full=True):
    kblk_crd = (None, None, kblk_idx, consumer_handle.index)
    cute.gemm(tiled_mma, tCtAcc, tCrA[kblk_crd], tCrB[kblk_crd], tCtAcc)
    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
consumer_handle.release()
```

The index stays fixed for four multiplies. The first starts the sum. The [`ACCUMULATE` flag](#ch08:tcgen05) tells every later multiply to include the previous contents of `tCtAcc`. When `kblk_idx` returns to zero in the second tile, the **fifth** multiply adds 14 to 30. Calling `release()` arranges for the [input slot to become reusable](#mma-stage-release) once the asynchronous multiply has finished consuming it.

| Tile | Positions along K | Start once | Restart each tile |
|:---|:---|:---|:---|
| 0 | 0–63 | 30, 30, 30, 30 | 30, 30, 30, 30 |
| 1 | 64–127 | 44, 44, 44, 44 | 14, 14, 14, 14 |
| Each of 2–7 | 128–511 | 44, 44, 44, 44 | 0, 0, 0, 0 |

Run `python3 kernels/matmul/trace.py --k 128` and then the full trace. Restarting the sum gives 14 at length 128 and **zero** at 512.

::: {.lab-source file="kernels/matmul/cute_blackwell_dense_gemm.py" lines="455-840" title="Steps 10a and 10b · Follow both pipelines through DenseGemmKernel.kernel"}
:::

### Get the 44 back to Python {#km-store}

After **eight** input releases on the probe, the leader calls [`acc_pipeline.producer_commit`](#src-cute_blackwell_dense_gemm-L800) **once**. `acc_pipeline.consumer_wait` gates the epilogue, the code that converts and writes the completed result.

Follow one [output subtile](#src-cute_blackwell_dense_gemm-L1012) through `epilogue_tma_store`. `tTR_tAcc_mn` selects its TMEM source. The copy to `tTR_rAcc` brings the sums into registers. The conversion keeps FP32 and the default `epilogue_op` leaves each value unchanged. `tRS_rC` supplies the copy to shared memory. The [proxy fence and block barrier](#ch03:rules-by-direction) make the threads’ writes visible to the TMA store.

::: {.lab-source file="kernels/matmul/cute_blackwell_dense_gemm.py" lines="940-1050" title="Read one output subtile, convert it and issue the TMA store"}
:::

[Back in the kernel](#src-cute_blackwell_dense_gemm-L832), the block synchronizes, frees TMEM and finishes the input pipeline. The destination is still the `c` the Python caller allocated. We can now check that the final store wrote 44 and all 262,143 zeros.

## Check the whole matrix before timing it {#km-check}

Move the second product from `k=63` to `k=64`. That one step crosses a tile boundary.

``` {.bash}
python3 kernels/matmul/check.py
```

On a B300 with the [GPU environment](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/kernels/matmul#gpu-setup), keep the Python files together.

``` {.bash}
python3 kernels/matmul/gemm.py --probe
python3 kernels/matmul/gemm.py --size 2048 --bench
```

At [the check in `main`](#src-gemm-L155), `c.fill_(float("nan"))` makes an unwritten zero visible. A cleared buffer would let a kernel that wrote just one number pass the sparse probe.

For the dense run the driver samples with seed 7, scales by 0.1 and rounds the inputs once to BF16. It compares to PyTorch using FP32 expansions with matmul precision `"highest"`, absolute tolerance 0.001 and zero relative tolerance. The [recorded B300 run](#gemm-results) used PyTorch `2.11.0+cu130` and CUTLASS DSL 4.9.0.

| Step | Median µs at 2,048 | Step | Median µs at 2,048 |
|:---|---:|:---|---:|
| 1 · Down columns | 30,169.41 | 7 · Warp quadrants | 654.78 |
| 2 · Across rows | 2,497.82 | 8 · Two slots | 879.26 |
| 3 · Shared tiles | 1,645.34 | 9 · Warp MMA | 105.22 |
| 4 · Eight rows | 1,109.92 | 10a · One block | 27.71 |
| 5 · Eight by eight | 574.30 | 10b · Paired blocks | 24.48 |
| 6 · Vector copies | 466.69 | | |

[`measure`](#src-gemm-L104) warms up three times and takes the median of nine [CUDA event intervals](#ch11:measure), one call per interval. Output stores count. Compilation, packing B, reference computation and comparison are outside the timer. Successive samples can reuse cached data. For step 10b, counting a multiply-add as two operations gives $2 × 2048^3$ operations in 24.48 µs, about 702 TFLOP/s.

:::: {#km-cost-test .checkpoint}
Can a faster multiply make a slower layer?

Suppose a new input layout requires 5 µs of extra packing **only** for the 24.48 µs version. Assume the calls run in sequence. Does it beat 27.71 µs for one projection? What if two projections share that packed matrix?

::: solution
One call costs $5+24.48=29.48$ µs. Two cost $5+2 × 24.48=53.96$ µs, compared with $2 × 27.71=55.42$ µs. The 5 µs is a hypothetical cost. In the actual comparison both Blackwell calls receive B already packed. When packing depends on a new activation, check how often it really can be shared.
:::
::::

If 44 is the score for key 2, its dot product is complete but its softmax weight can still change with the next **key**. [FlashAttention-4](#kernel-fa4) handles that dependency across tiles.
